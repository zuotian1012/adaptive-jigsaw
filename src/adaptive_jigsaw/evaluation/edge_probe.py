"""Input-only static edge-score probe. Does not solve or load ground truth."""
from __future__ import annotations
import argparse
import hashlib
import math
import os
from pathlib import Path
import sys
import time

from .mismatch import ROOT, OPPOSITE, read, write, digest


def probe(spec, out):
    started = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    (out/"temp").mkdir()
    os.environ.update(ZOLVER_TEMP_DIR=str(out/"temp"), NUMBA_CACHE_DIR=str(out/"numba_cache"), MPLBACKEND="Agg")
    sys.path.insert(0, str(ROOT/"third_party/Zolver"))
    import numpy as np
    from Img import filters
    from Puzzle.Puzzle import Puzzle
    from Puzzle import Distance
    from Puzzle.Mover import stick_pieces
    from adaptive_jigsaw.solvers.frame_edges import frame_corner_signature
    from adaptive_jigsaw.solvers.storage import compact_piece_factory
    from adaptive_jigsaw.solvers.identity import match_pixels
    from adaptive_jigsaw.data.prepare import load_prepared
    from adaptive_jigsaw.solvers.zolver import snapshot_edges

    filters.my_find_corner_signature = frame_corner_signature
    filters.PuzzlePiece = compact_piece_factory(filters.PuzzlePiece)
    filters.cpu_count = lambda: 2
    prepared = Path(spec['prepared_sample'])
    metadata, labels = load_prepared(prepared)
    baseline = Path(spec['baseline_run'])
    environment = read(baseline/'environment.json')
    image = prepared.parent/metadata['solver_image']
    assert digest(prepared) == environment['prepared_sha256']
    assert digest(image) == environment['input_sha256']
    puzzle = Puzzle(str(image), green_screen=False, allow_rotation=False)
    matches = match_pixels([np.array(list(p.pixels), dtype=np.int64) for p in puzzle.pieces_], labels, metadata['pieces'])
    previous = read(baseline/'identity_mapping.json')['matches']
    assert matches == [{k:v for k,v in m.items() if k != 'observed_edge_types'} for m in previous]
    ids = {p:m['piece_id'] for p,m in zip(puzzle.pieces_,matches)}
    baseline_types = {p['piece_id']:{e['direction']:e['type'] for e in p['edges']} for p in read(baseline/'frame_edge_audit.json')['edge_types']}
    for p in puzzle.pieces_:
        assert {e.direction.name:e.type.name for e in p.edges_} == baseline_types[ids[p]]
    if (baseline/'upstream_layout.json').exists():
        original = {p['piece_id']:p['initial_edges'] for p in read(baseline/'upstream_layout.json')['placements']}
        assert all(snapshot_edges(p) == original[ids[p]] for p in puzzle.pieces_)
    write(out/'extracted_edges.json', {'pieces':[{'piece_id':ids[p], 'edges':[{'direction':e.direction.name,'type':e.type.name,'shape':np.asarray(e.shape).tolist(),'color':np.asarray(e.color).tolist()} for e in p.edges_]} for p in puzzle.pieces_]})
    edges = [(p,e) for p in puzzle.pieces_ for e in p.edges_ if e.type.name != 'BORDER']
    edges.sort(key=lambda pe:hashlib.sha256(f"edge-v1:{spec['grid']}:{spec['sample_id']}:{ids[pe[0]]}:{pe[1].direction.name}".encode()).hexdigest())
    queries = edges[:spec['query_limit']]
    original_shapes = {e:np.copy(e.shape) for p in puzzle.pieces_ for e in p.edges_}
    results = []
    for p,e in queries:
        candidates = []
        for candidate in puzzle.pieces_:
            if candidate is p:
                continue
            target = next(x for x in candidate.edges_ if x.direction.name == OPPOSITE[e.direction.name])
            if not e.is_compatible(target):
                continue
            for x in candidate.edges_: x.backup_shape()
            try:
                stick_pieces(e,candidate,target,allow_rotation=False)
                score = float(Distance.generated_edge_compute(target,e))
                delta,_ = Distance.dist_edge(target.shape[0],target.shape[-1],e.shape[0],e.shape[-1])
                raw_shape = float(Distance.diff_match_edges2(np.asarray(target.shape),np.asarray(e.shape)))
                shape_multiplier = 1+(-1.05*raw_shape)/(-0.05-raw_shape)*0.001
                length_multiplier = 1+math.sqrt(delta)*0.3
                # Algebraic decomposition of the original returned score, no replacement scoring.
                color = score/(shape_multiplier*length_multiplier)
                assert math.isfinite(score)
                candidates.append({'piece_id':ids[candidate], 'score':score, 'color':color,
                                   'shape_fraction':raw_shape,'shape_multiplier':shape_multiplier,'length_multiplier':length_multiplier})
            finally:
                for x in candidate.edges_: x.restore_backup_shape()
        results.append({'piece_id':ids[p], 'direction':e.direction.name, 'candidates':candidates})
    assert all(np.array_equal(e.shape,shape) for e,shape in original_shapes.items())
    write(out/'scores.json', {'spec':spec,'ground_truth_loaded':False,'solve_executed':False,
                            'input_identity_and_types_reproduced':True,'shapes_restored':True,
                            'available_queries':len(edges),'selected_queries':len(queries),'queries':results,
                            'seconds':time.perf_counter()-started})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('selection',type=Path)
    parser.add_argument('index',type=int)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    probe(read(args.selection)['samples'][args.index],args.output.resolve())


if __name__ == '__main__':
    main()
