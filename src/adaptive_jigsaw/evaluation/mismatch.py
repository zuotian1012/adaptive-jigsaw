"""Post-hoc mismatch diagnostics; never updates baseline predictions or metrics."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
VECTORS = {"N": (-1, 0), "E": (0, 1), "S": (1, 0), "W": (0, -1)}
OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def category(record):
    m = record["metrics"]["strict"]
    if record["status"] != "ok":
        return record["status"]
    return "exact" if m["exact_match"] else "legal_wrong" if m["valid_layout"] else "invalid_output"


def parse_log(text):
    """Log coordinates are (graph y, graph x), not normalized image positions."""
    placements = [{"step": 1, "coord": [0, 0], "phase": "border", "fallback": False}]
    phase, fallback, reductions, fallback_calls = "border", False, 0, []
    for line in text.splitlines():
        if ">>> START solve middle" in line:
            phase = "middle"
        if "Fall back to a worst" in line:
            reductions += 1
        if "Fail to solve the puzzle with" in line:
            fallback = True
            fallback_calls.append({"step": len(placements)+1, "phase": phase, "message": line})
        match = re.search(r"Placed: TypePiece\.\w+ at \((-?\d+), (-?\d+)\)", line)
        if match:
            placements.append({"step": len(placements)+1, "coord": list(map(int, match.groups())),
                               "phase": phase, "fallback": fallback})
            fallback = False
    if ">>> START solving puzzle" not in text:
        placements = []
    occupied, duplicates = set(), []
    for p in placements:
        c = tuple(p["coord"])
        if c in occupied:
            duplicates.append(p)
        occupied.add(c)
    ys, xs = [c[0] for c in occupied], [c[1] for c in occupied]
    return {"placement_count": len(placements), "unique_coordinates": len(occupied),
            "duplicate_placements": duplicates, "fallback_calls": fallback_calls,
            "neighbor_priority_reductions": reductions,
            "span_rows_cols": [max(ys)-min(ys)+1, max(xs)-min(xs)+1] if occupied else None,
            "placements": placements}


def layout_diagnostics(placements, truth):
    """Anchor-relative first divergence is invariant to final normalization shifts."""
    if not placements:
        return {}
    anchor = truth[placements[0]["piece_id"]]
    positions = {p["piece_id"]: (-p["upstream_xy"][1], p["upstream_xy"][0]) for p in placements}
    first = None
    offsets = Counter()
    for i, p in enumerate(placements):
        sid = p["piece_id"]
        row, col = positions[sid]
        expected = [truth[sid][0]-anchor[0], truth[sid][1]-anchor[1]]
        offsets[(row-expected[0], col-expected[1])] += 1
        if first is None and [row, col] != expected:
            first = {"step": i+1, "piece_id": sid, "observed_relative": [row, col], "expected_relative": expected}
    # Connected components of correctly reconstructed undirected neighbor links.
    inverse = {tuple(v): k for k, v in truth.items()}
    graph = {sid: set() for sid in positions}
    correct, wrong = 0, 0
    p_inverse = {v: k for k, v in positions.items()}
    for sid, (r, c) in positions.items():
        for dr, dc in ((1, 0), (0, 1)):
            other = p_inverse.get((r+dr, c+dc))
            if other is not None:
                if inverse.get((truth[sid][0]+dr, truth[sid][1]+dc)) == other:
                    graph[sid].add(other); graph[other].add(sid); correct += 1
                else:
                    wrong += 1
    unseen, sizes = set(graph), []
    while unseen:
        stack, size = [unseen.pop()], 0
        while stack:
            sid = stack.pop(); size += 1
            adjacent = graph[sid] & unseen
            unseen -= adjacent; stack.extend(adjacent)
        sizes.append(size)
    return {"first_anchor_relative_error": first, "displacement_groups": len(offsets),
            "largest_displacement_group": max(offsets.values()),
            "correct_neighbor_components": sorted(sizes, reverse=True),
            "correct_undirected_links": correct, "wrong_undirected_links": wrong}


def edge_type_diagnostics(audit, truth):
    edges = {p["piece_id"]: {e["direction"]: e["type"] for e in p["edges"]} for p in audit["edge_types"]}
    inverse = {tuple(v): k for k, v in truth.items()}
    mismatch, incompatible = [], []
    for sid, (r, c) in truth.items():
        for d, (dr, dc) in VECTORS.items():
            other = inverse.get((r+dr, c+dc))
            kind = edges[sid][d]
            if (kind == "BORDER") != (other is None):
                mismatch.append([sid, d, kind])
            if other is not None and {kind, edges[other][OPPOSITE[d]]} != {"HEAD", "HOLE"}:
                incompatible.append([sid, d, other])
    return {"border_location_mismatches": mismatch, "incompatible_true_directed_edges": incompatible}


def scan(suite, out):
    out.mkdir(parents=True, exist_ok=False)
    state = read(suite/"state.json")
    assert state["status"] == "complete"
    rows, selected, hashes = [], [], {}
    for g, entry in state["grids"].items():
        grid, batch = int(g), Path(entry["run_dir"])
        assert read(batch/"verification.json")["audit_passed"]
        # Diagnose the exact frozen source, not a later modified implementation.
        for name, sha in read(batch/"code_manifest.json").items():
            assert digest(ROOT/name) == sha, name
        records = read(batch/"records.json")["records"]
        assert len(records) == len({r['sample_id'] for r in records}) == 500
        hashes[str(batch/"records.json")] = digest(batch/"records.json")
        for r in records:
            row = {"grid": grid, "sample_id": r["sample_id"], "category": category(r),
                   "status": r["status"], "metrics": r["metrics"]["strict"], "run_dir": r.get("run_dir")}
            truth = read(ROOT/"data/raw/JigShape"/r["puzzle_id"]/"ground_truth.json")["id_to_position"]
            if r.get("run_dir"):
                run = Path(r["run_dir"])
                log = run/"solver.log"
                if log.exists():
                    hashes[str(log)] = digest(log)
                    row["log"] = parse_log(log.read_text(encoding="utf-8", errors="replace"))
                if (run/"upstream_layout.json").exists():
                    raw = read(run/"upstream_layout.json")["placements"]
                    assert len(raw) == grid*grid
                    assert [list(reversed(p['upstream_xy'])) for p in raw] == [p['coord'] for p in row['log']['placements']]
                    row["layout"] = layout_diagnostics(raw, truth)
                if r.get("frame_edge_audit"):
                    row["edge_types"] = edge_type_diagnostics(r["frame_edge_audit"], truth)
            rows.append(row)
        for cat in ("exact", "legal_wrong", "invalid_output", "geometry_failed"):
            pool = [r for r in records if category(r) == cat]
            chosen = min(pool, key=lambda r: hashlib.sha256(f"mismatch-v1:{grid}:{cat}:{r['sample_id']}".encode()).hexdigest())
            selected.append({"grid": grid, "category": cat, "sample_id": chosen['sample_id'],
                             "prepared_sample": chosen['prepared_sample'], "baseline_run": chosen['run_dir'],
                             "puzzle_id": chosen['puzzle_id'], "query_limit": 128})
    write(out/"all_samples.json", {"samples": rows})
    write(out/"probe_selection.json", {"rule": "minimum SHA256(mismatch-v1:grid:category:ID) per grid and outcome stratum; diagnostic selection, not representative", "samples": selected})
    write(out/"input_hashes.json", hashes)
    return rows, selected


def rank_interval(scores, target, key="score", tolerance=1e-9):
    """Conservative tie interval; excludes no candidate by its target identity."""
    target_rows = [x for x in scores if x["piece_id"] == target]
    if not target_rows:
        return None
    value = target_rows[0][key]
    eps = tolerance * max(1, abs(value))
    return [1+sum(x[key] < value-eps for x in scores), sum(x[key] <= value+eps for x in scores)]


def summarize_analysis(out):
    """Join completed input-only scores to truth, strictly after score persistence."""
    rows = read(out/'all_samples.json')['samples']
    summaries = {}
    for grid in (4,8,16):
        subset = [r for r in rows if r['grid']==grid]
        wrong = [r for r in subset if r['category'] in ('legal_wrong','invalid_output')]
        duplicate_rows = [r for r in subset if r['category']=='geometry_failed']
        summaries[str(grid)] = {
            'categories':dict(Counter(r['category'] for r in subset)),
            'geometry_all_placements_logged':sum(r['log']['placement_count']==grid*grid for r in duplicate_rows),
            'geometry_with_duplicate_coordinates':sum(bool(r['log']['duplicate_placements']) for r in duplicate_rows),
            'geometry_duplicate_placement_events':sum(len(r['log']['duplicate_placements']) for r in duplicate_rows),
            'geometry_duplicate_events_using_fallback':sum(d['fallback'] for r in duplicate_rows for d in r['log']['duplicate_placements']),
            'first_wrong_phase':dict(Counter(r['log']['placements'][r['layout']['first_anchor_relative_error']['step']-1]['phase'] for r in wrong)),
            'first_wrong_using_fallback':sum(r['log']['placements'][r['layout']['first_anchor_relative_error']['step']-1]['fallback'] for r in wrong),
            'edge_type_audited_samples':sum('edge_types' in r for r in subset),
            'samples_with_boundary_type_mismatch':sum(bool(r.get('edge_types',{}).get('border_location_mismatches')) for r in subset),
            'samples_with_incompatible_true_neighbors':sum(bool(r.get('edge_types',{}).get('incompatible_true_directed_edges')) for r in subset),
        }
    probe_summaries, query_rows = [], []
    for run in read(out/'probe_runs.json')['runs']:
        assert run['returncode']==0,run
        p = Path(run['output']); result = read(p/'scores.json'); spec = result['spec']
        truth = read(ROOT/'data/raw/JigShape'/spec['puzzle_id']/'ground_truth.json')['id_to_position']
        inverse = {tuple(v):k for k,v in truth.items()}
        counts = Counter(); lengths, shapes, ranks = [], [], []
        for q in result['queries']:
            r,c = truth[q['piece_id']]; dr,dc = VECTORS[q['direction']]
            target = inverse.get((r+dr,c+dc))
            if target is None:
                counts['nonborder_edge_on_true_boundary'] += 1
                continue
            counts['queries'] += 1
            scores = q['candidates']
            interval = rank_interval(scores,target)
            color_interval = rank_interval(scores,target,'color')
            counts['candidate_pairs'] += len(scores)
            for x in scores:
                lengths.append(x['length_multiplier']); shapes.append(x['shape_multiplier'])
            if interval is None:
                counts['true_candidate_excluded'] += 1
            else:
                ranks.append(interval[0])
                counts['strict_top1'] += interval==[1,1]
                counts['top1_including_ties'] += interval[0]==1
                counts['top5_conservative'] += interval[1]<=5
                counts['color_strict_top1'] += color_interval==[1,1]
                counts['true_rank_interval_changed_by_geometry'] += interval != color_interval
            best = min(scores,key=lambda x:x['score']) if scores else None
            color_best = min(scores,key=lambda x:x['color']) if scores else None
            counts['top_choice_changed_by_geometry'] += bool(best and color_best and best['piece_id']!=color_best['piece_id'])
            detail = {'grid':spec['grid'],'category':spec['category'],'sample_id':spec['sample_id'],
                      'piece_id':q['piece_id'],'direction':q['direction'],'true_neighbor':target,
                      'true_rank_interval':interval,'color_true_rank_interval':color_interval,
                      'candidate_count':len(scores),'best_candidate':best,
                      'true_candidate':next((x for x in scores if x['piece_id']==target),None)}
            query_rows.append(detail)
        probe_summaries.append({'spec':spec,'counts':dict(counts),'available_queries':result['available_queries'],
                                'length_multiplier_range':[min(lengths),max(lengths)],
                                'shape_multiplier_range':[min(shapes),max(shapes)],
                                'worst_true_rank':max(ranks) if ranks else None,
                                'scores_path':str(p/'scores.json')})
    result = {'population':summaries,'probes':probe_summaries,'scope':'Static pairwise rankings on outcome-stratified diagnostic samples; not live decision traces or population estimates.'}
    write(out/'summary.json',result)
    write(out/'edge_rank_details.json',{'queries':query_rows})
    return result


def first_error_scores(out):
    """Post-hoc scores at the first divergent slot, using persisted input edges.

    No solver invocation. Local pool omits live corner/size checks; true-versus-
    chosen comparison is reported separately from its diagnostic pool rank.
    """
    import os
    import sys
    import numpy as np
    os.environ['NUMBA_CACHE_DIR'] = str(out/'diagnostic_numba_cache')
    sys.path.insert(0,str(ROOT/'third_party/Zolver'))
    from Puzzle.Edge import Edge
    from Puzzle.Distance import generated_edge_compute
    rows = read(out/'all_samples.json')['samples']
    results = []
    for run in read(out/'probe_runs.json')['runs']:
        spec = run['spec']
        row = next(r for r in rows if r['grid']==spec['grid'] and r['sample_id']==spec['sample_id'])
        if row['category'] not in ('legal_wrong','invalid_output'):
            continue
        first = row['layout']['first_anchor_relative_error']
        raw = read(Path(spec['baseline_run'])/'upstream_layout.json')['placements']
        prior = raw[:first['step']-1]
        truth = read(ROOT/'data/raw/JigShape'/spec['puzzle_id']/'ground_truth.json')['id_to_position']
        anchor = truth[raw[0]['piece_id']]
        rc = first['observed_relative']
        true_id = next((k for k,v in truth.items() if v==[rc[0]+anchor[0],rc[1]+anchor[1]]),None)
        phase = row['log']['placements'][first['step']-1]['phase']
        coordinates = {(-p['upstream_xy'][1],p['upstream_xy'][0]):p['piece_id'] for p in prior}
        neighbors = []
        for direction,(dr,dc) in VECTORS.items():
            sid = coordinates.get((rc[0]+dr,rc[1]+dc))
            if sid: neighbors.append((sid,OPPOSITE[direction]))
        edges = {p['piece_id']:{e['direction']:e for e in p['edges']} for p in read(Path(run['output'])/'extracted_edges.json')['pieces']}
        remaining = set(edges)-{p['piece_id'] for p in prior}
        scores = []
        for sid in sorted(remaining):
            is_border = any(e['type']=='BORDER' for e in edges[sid].values())
            if is_border != (phase=='border'):
                continue
            terms=[]
            for neighbor, direction in neighbors:
                a, b = edges[neighbor][direction], edges[sid][OPPOSITE[direction]]
                if {a['type'],b['type']} != {'HEAD','HOLE'}:
                    break
                if phase=='border' and not any(edges[neighbor][d]['type']==edges[sid][d]['type']=='BORDER' for d in VECTORS):
                    break
                ashape,bshape = np.array(a['shape']),np.array(b['shape'])
                bshape = bshape+ashape[0]-bshape[-1]
                value=float(generated_edge_compute(Edge(bshape,b['color']),Edge(ashape,a['color'])))
                terms.append({'neighbor':neighbor,'query_direction':direction,'score':value})
            else:
                if terms:scores.append({'piece_id':sid,'score':sum(t['score'] for t in terms),'terms':terms})
        chosen = next(x for x in scores if x['piece_id']==first['piece_id'])
        target = next((x for x in scores if x['piece_id']==true_id),None)
        results.append({'spec':spec,'step':first['step'],'phase':phase,'neighbors':neighbors,
                        'chosen':chosen,'true_alternative':target,'true_piece_still_unplaced':true_id in remaining,
                        'true_rank_in_local_pool':rank_interval(scores,true_id),'local_pool_size':len(scores),
                        'candidates':scores,'scope':'Static sum at first erroneous slot. Includes phase, orientation, head/hole, border alignment; omits live corner/size filtering. Not a captured best_diff trace.'})
    write(out/'first_error_scores.json',{'samples':results})
    return results


def shape_resolution(out):
    """Inspect distances hidden by the upstream shape scorer's 5-pixel threshold."""
    import numpy as np
    results=[]
    for run in read(out/'probe_runs.json')['runs']:
        p=Path(run['output']); scores=read(p/'scores.json')
        edges={(piece['piece_id'],e['direction']):np.array(e['shape']) for piece in read(p/'extracted_edges.json')['pieces'] for e in piece['edges']}
        maxima=[]; means=[]; unequal=0
        for q in scores['queries']:
            a=edges[q['piece_id'],q['direction']]
            for c in q['candidates']:
                b=edges[c['piece_id'],OPPOSITE[q['direction']]]
                b=b+a[0]-b[-1]
                # Match generated_edge_compute(target, query) and its truncation order.
                x,y=b,a
                unequal+=len(x)!=len(y)
                if len(y)>len(x):x,y=y,x
                distances=np.linalg.norm(x[:len(y)]-y[::-1],axis=1)
                maxima.append(float(distances.max()));means.append(float(distances.mean()))
                assert abs(float(np.mean(distances>5))-c['shape_fraction'])<1e-12
        results.append({'spec':run['spec'],'pairs':len(maxima),'max_point_distance_pixels':max(maxima),
                        'max_mean_distance_pixels':max(means),'nonidentical_pairs':sum(x>0 for x in maxima),
                        'unequal_contour_lengths':unequal})
    write(out/'shape_resolution.json',{'samples':results})
    return results


def strategy_probes(out):
    """Minimal calls to original methods, with no changes to upstream files."""
    import sys
    sys.path.insert(0,str(ROOT/'third_party/Zolver'))
    from Puzzle.Puzzle import Puzzle
    from Puzzle.Enums import Strategy
    class Edge:
        def __init__(self,connected):self.connected=connected
    p=Puzzle.__new__(Puzzle);p.extremum=(0,0,1,1);p.strategy=Strategy.NAIVE
    stale,valid,candidate=Edge(True),Edge(False),Edge(False)
    selected=p.best_diff({stale:{candidate:1.0},valid:{candidate:2.0}},[],[])
    first={'strategy':'NAIVE','selected_connected_edge':selected[0] is stale,'selected_score':1.0,'available_unconnected_score':2.0}
    p.strategy=Strategy.BORDER;p.log=lambda *args:None
    seen=[]
    def observe(*args):
        seen.append(p.strategy.name);return None,None
    p.best_diff=observe
    p.fallback({},[],[],strat=Strategy.FILL)
    second={'requested_fallback':'FILL','actual_strategy':seen,'restored_strategy':p.strategy.name}
    result={'naive_connected_edge_probe':first,'fallback_argument_probe':second,
            'scope':'Minimal source behavior probes; no baseline modifications.'}
    write(out/'strategy_probes.json',result)
    return result
