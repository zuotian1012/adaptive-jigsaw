"""Evaluate a local layout or a frozen list of source instances in a fresh run."""
from pathlib import Path
import argparse
import json
import os
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
for name, directory in (("NUMBA_CACHE_DIR", "jit"), ("MPLCONFIGDIR", "mpl")):
    path = ROOT/"runs"/"solver-runtime"/directory
    path.mkdir(exist_ok=True, parents=True)
    os.environ[name] = str(path)
import numpy as np
import torch
from adaptive_jigsaw.evaluation.metrics import evaluate
from autojigsaw.assembly import (static_search, add_swap_candidates, rerank,
                                  local_accuracy, DIRECTIONS)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as dest:
        json.dump(value, dest, indent=2, ensure_ascii=False, allow_nan=False)
    temp.replace(path)


def model_for(args):
    from autojigsaw.network import JigsawNetwork
    import hashlib
    import io
    model = JigsawNetwork()
    path = args.checkpoint
    raw = path.read_bytes()
    checkpoint = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["network_state"], strict=True)
    return model.to(args.device).eval(), hashlib.sha256(raw).hexdigest()


def measure(result, truth):
    return evaluate(result["pieces"], truth, execution_ok=result["status"] == "ok", align=False)


def evaluate_neighbors(model, state, positions, modes, static, limit):
    """Conditioned placement benchmark after solving. Never used to choose a board.

    Reveal up to all neighbors of a fixed query cell; compare every piece as a candidate.
    Exclude only revealed pieces, not hidden pieces. Queries with no feasible true
    candidate are retained as misses. Sample query positions independently of scores.
    """
    count = len(positions)
    size = int(count**0.5)
    layout = np.full((size, size), -1)
    layout[positions[:, 0], positions[:, 1]] = np.arange(count)
    if (layout < 0).any():
        raise ValueError("Invalid ground truth layout")
    generator = np.random.default_rng(62)
    cells = generator.choice(count, size=min(count, limit), replace=False)
    hits = dict.fromkeys(modes, 0)
    device = state.scores[static].device
    for cell in cells:
        row, col = divmod(int(cell), size)
        neighbors = np.full(4, -1)
        for side, (dr, dc) in enumerate(DIRECTIONS):
            r, c = row+dr, col+dc
            if 0 <= r < size and 0 <= c < size:
                neighbors[side] = layout[r, c]
        candidates = np.setdiff1d(np.arange(count), neighbors)
        ids = torch.as_tensor(candidates, device=device)
        contexts = torch.as_tensor(neighbors, device=device).expand(len(candidates), -1)
        for mode in modes:
            score = model.score_context(state, ids, contexts, mode=mode, static=static)
            if bool(torch.isfinite(score).any()) and candidates[int(score.argmax())] == layout[row,col]:
                hits[mode] += 1
    return {name: dict(top1=value/len(cells), hits=value, queries=len(cells))
            for name, value in hits.items()}


@torch.inference_mode()
def evaluate_one(model, args, spec=None):
    from autojigsaw.data_stream import build_sample, extract_layout
    start = time.perf_counter()
    if spec is not None:
        sample, geometry = build_sample(spec, return_geometry=True)
        expected_hash = spec.get("layout_sha256")
        if expected_hash and str(sample["input_sha256"]) != expected_hash:
            raise ValueError(f"Unexpected layout hash for {spec['source']}")
        positions = np.asarray(sample["positions"], dtype=int)
    else:
        sample, geometry = extract_layout(args.layout, args.grid)
        positions = None
    timings = dict(input_seconds=time.perf_counter()-start)
    features = {k:sample[k] for k in ("patches","a","b","color","shape")}
    ids = geometry["identities"]
    if not (np.array_equal(ids[:,0]*4+ids[:,1], features["a"])
            and np.array_equal(ids[:,2]*4+ids[:,3], features["b"])):
        raise ValueError("Static score ordering does not match geometry identities")
    t = time.perf_counter()
    state = model.score_static(features)
    scores = state.scores[args.static].detach().cpu().numpy()
    timings["neural_seconds"] = time.perf_counter()-t
    original, candidates, table = static_search(geometry, -scores)
    t = time.perf_counter()
    proposals = add_swap_candidates(candidates,table,geometry["kinds"],args.swap_budget) if args.context else []
    timings["proposal_seconds"] = time.perf_counter()-t
    predictions = {"accurate": original}
    use_agent = getattr(args,"agent",False)
    use_rebuild = getattr(args,"rebuild",False) or use_agent
    use_cycle = getattr(args,"cycle",False) or use_rebuild
    if getattr(args,"reciprocal",False) or use_cycle:
        from autojigsaw.reciprocal import refine
        predictions["reciprocal"] = refine(original,geometry["kinds"],table,candidates)
    if use_cycle:
        from autojigsaw.cycles import refine_cycles
        predictions["cycle"] = refine_cycles(original,predictions["reciprocal"],geometry["kinds"],table,candidates)
    if use_rebuild:
        from autojigsaw.rebuild import rebuild
        predictions["rebuild"] = rebuild(predictions["cycle"],geometry["kinds"],table)
    if use_agent:
        from autojigsaw.planner import plan
        predictions["agent"] = plan(predictions["rebuild"],geometry["kinds"],table)
    for mode in args.context:
        result = rerank(model, state, proposals, static=args.static, mode=mode)
        if result is None:
            result = dict(original, rerank_status="no_legal_alternative")
        predictions[mode] = result
    timings["all_variants_seconds"] = time.perf_counter()-start
    record = dict(status=original["status"], spec=spec, timing=timings, predictions=predictions)
    if spec is None and args.truth:
        decoded = read(args.truth)
        source = decoded.get("id_to_position", decoded)
        positions = np.array([source[str(i)] for i in range(len(geometry["kinds"]))])
    if positions is not None:
        truth = {str(i):v.tolist() for i,v in enumerate(positions)}
        record["local_seam"] = local_accuracy(features, positions, scores)
        record["metrics"] = {name:measure(r,truth) for name,r in predictions.items()}
        if args.context and args.diagnostic_holes:
            record["conditional_hole_probe"] = evaluate_neighbors(
                model,state,positions,args.context,args.static,args.diagnostic_holes)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--layout", type=Path)
    input_group.add_argument("--manifest", type=Path, help="JSON list or {samples:[{split,grid,source}]} ")
    input_group.add_argument("--source")
    parser.add_argument("--grid", type=int, choices=[4,8,12,16])
    parser.add_argument("--split", choices=["train","validation"], default="validation")
    parser.add_argument("--truth", type=Path, help="For scoring only, after reconstruction")
    parser.add_argument("--checkpoint", type=Path, required=True, help="New AutoJigsaw checkpoint")
    parser.add_argument("--static", choices=["fixed","gate"], default="fixed")
    parser.add_argument("--context", nargs="*", choices=["sum","mlp","transformer"], default=["sum"])
    parser.add_argument("--swap-budget", type=int, default=12)
    parser.add_argument("--diagnostic-holes",type=int,default=0,
                        help="Number of post-solve, truth-conditioned placement queries per puzzle")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reciprocal",action="store_true",help="Also run E2 mutual-best confidence refinement")
    parser.add_argument("--cycle",action="store_true",help="Also evaluate E2 and E3 four-piece loop reasoning")
    parser.add_argument("--rebuild",action="store_true",help="Also evaluate E2, E3 and E4 local reassembly")
    parser.add_argument("--agent",action="store_true",help="Evaluate E1 through E5 multi-step search")
    parser.add_argument("--output", type=Path, required=True, help="New directory for records")
    args = parser.parse_args()
    args.rebuild = args.rebuild or args.agent
    args.cycle = args.cycle or args.rebuild
    if (args.source or args.layout) and args.grid is None:
        parser.error("The local/remote single-sample mode needs --grid")
    if args.swap_budget < 0 or args.diagnostic_holes < 0:
        parser.error("Budgets must be nonnegative")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("--output must be a new or empty directory")
    torch.set_num_threads(2)
    model, digest = model_for(args)
    if args.manifest:
        specs = read(args.manifest)
        if isinstance(specs,dict):
            specs = specs["samples"]
        if not isinstance(specs,list) or not specs:
            parser.error("The manifest must contain at least one sample")
    else:
        specs = [dict(split=args.split,grid=args.grid,source=args.source) if args.source else None]
    save(args.output/"settings.json",dict(checkpoint_sha256=digest,static=args.static,context=args.context,
         swap_budget=args.swap_budget,diagnostic_holes=args.diagnostic_holes,device=args.device,
         inputs=specs,layout=str(args.layout) if args.layout else None,reciprocal=args.reciprocal or args.cycle,
         cycle=args.cycle,rebuild=args.rebuild,agent=args.agent))
    rows = []
    for i, spec in enumerate(specs):
        try:
            record = evaluate_one(model,args,spec)
        except Exception:
            record = dict(status="error",spec=spec,error=traceback.format_exc())
        save(args.output/f"{i:04d}.json",record)
        rows.append(record)
        print(i,spec,record["status"],record.get("error","").splitlines()[-1:],flush=True)
    labeled = args.truth is not None or specs[0] is not None
    summary = dict(attempted=len(rows),execution_errors=sum(r["status"] == "error" for r in rows))
    if labeled:
        variants = ["accurate",*args.context]
        if args.reciprocal or args.cycle:
            variants.append("reciprocal")
        if args.cycle:
            variants.append("cycle")
        if args.rebuild:
            variants.append("rebuild")
        if args.agent:
            variants.append("agent")
        for name in variants:
            metrics = [r.get("metrics",{}).get(name,{}) for r in rows]
            summary[name] = dict(pa=sum(m.get("strict_pa",0) for m in metrics)/len(rows),
                                 em_count=sum(m.get("strict_position_em",0) for m in metrics))
    save(args.output/"summary.json",summary)
    if summary["execution_errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
