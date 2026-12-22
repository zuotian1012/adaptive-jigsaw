"""Fixed-orientation assembly from a table of seam costs. Lower cost is better."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from threading import RLock
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import time

import numpy as np
from adaptive_jigsaw.features.seam import cost_tensor
from adaptive_jigsaw.solvers import accurate, neural_search
from autojigsaw.legality import as_board as _as_board, repair_board


ROOT = Path(__file__).resolve().parents[1]
_SOLVE_LOCK = RLock()  # Upstream Puzzle installs process-global scoring callbacks.
DIRECTIONS = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]])


def _energy(board, table):
    return float(table[1, board[:, :-1], board[:, 1:]].sum() +
                 table[2, board[:-1], board[1:]].sum())


def _as_pieces(board):
    return [dict(piece_id=str(board[r, c]), row=int(r), col=int(c), rotation_quarters=0)
            for r, c in np.ndindex(board.shape)]


def enforce_layout(result, size, kinds=None, table=None):
    """Normalize finished layouts. Only invalid ones need the CNN seam table."""
    if result["status"] != "ok":
        return result
    pieces = result["pieces"]
    board = _as_board(pieces, size)
    if board is not None:
        return dict(result, pieces=_as_pieces(board), layout_repaired=False)
    if kinds is None or table is None or len(kinds) != size**2:
        raise ValueError("Invalid layout requires matching geometry and seam scores")
    board, diagnostics = repair_board(pieces, kinds, table)
    fixed = _as_pieces(board)
    if _as_board(fixed, size) is None:
        raise RuntimeError("Repair did not produce a permutation")
    return dict(result, pieces=fixed, layout_repaired=True, repair_details=diagnostics)


def static_search(geometry, costs):
    """Use the legacy search budget and collect alternatives it already computed.

    Call once per sample/checkpoint; re-use the exact returned candidates for
    every contextual method. No truth fields are consulted.
    """
    costs = np.asarray(costs).reshape(-1)
    ids = geometry["identities"]
    if len(costs) != len(ids) or not np.isfinite(costs).all():
        raise ValueError("Expected a finite cost for every legal edge pair")
    table = cost_tensor(ids, costs, len(geometry["kinds"]))
    candidates, trace = {}, []
    size = int(round(len(geometry["kinds"]) ** 0.5))

    def collect(result, name):
        if result.get("status") == "ok":
            board = _as_board(result.get("pieces", []), size)
            if board is not None and np.isfinite(_energy(board, table)):
                candidates.setdefault(board.tobytes(), (name, board))

    def record(original, name):
        def wrapper(*args, **kwargs):
            result = original(*args, **kwargs)
            collect(result, name)
            return result
        return wrapper

    zolver = neural_search.solve
    def traced_zolver(*args, **kwargs):
        tags = ("zolver_direct", "zolver_relative", "color_zolver")
        tag = tags[len(trace)]
        response = zolver(*args, **kwargs)
        trace.append(dict(variant=tag, status=response["status"], error=response.get("error"),
                          seconds=response["solve_seconds"]))
        collect(response, tag)
        return response

    temporary_root = ROOT / "runs" / "solver-runtime"
    temporary_root.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with _SOLVE_LOCK, TemporaryDirectory(dir=temporary_root) as temp, ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, ZOLVER_TEMP_DIR=temp))
        static_predict = lambda features, checkpoint: -costs
        for mod in (accurate, neural_search):
            stack.enter_context(patch.object(mod, "predict", static_predict))
        stack.enter_context(patch.object(neural_search, "solve", traced_zolver))
        for mod, name in ((accurate, "assemble"), (accurate, "region_solve"),
                          (accurate, "enhanced"), (neural_search, "constraint_solve"),
                          (neural_search, "beam_solve")):
            stack.enter_context(patch.object(mod, name, record(getattr(mod, name), name)))
        result = accurate.accurate(geometry, {"mean": [0.0] * 48})
    result = enforce_layout(result, size, geometry["kinds"], table)
    result["zolver_trace"] = trace
    result["assembly_seconds"] = time.perf_counter() - start
    # Keep the historical winner first for deterministic ties.
    board = _as_board(result.get("pieces", []), size)
    ordered = []
    if board is not None and np.isfinite(_energy(board, table)):
        ordered.append(("accurate", board))
        candidates.pop(board.tobytes(), None)
    ordered.extend(candidates.values())
    return result, ordered, table


def add_swap_candidates(candidates, table, kinds, limit=12):
    """Take the lowest static energy legal swaps from the original winner.

    Every reranker sees the same proposals including the original winner.
    No ground truth or model-specific proposal selection.
    """
    if not candidates or not limit:
        return list(candidates)
    base = candidates[0][1]
    n = base.size
    flat = base.ravel().copy()
    groups = {}
    for index, piece in enumerate(flat):
        groups.setdefault(tuple(kinds[piece]), []).append(index)
    ranked = []
    for group in groups.values():
        for j, left in enumerate(group):
            for right in group[j+1:]:
                flat[left], flat[right] = flat[right], flat[left]
                energy = _energy(flat.reshape(base.shape), table)
                flat[left], flat[right] = flat[right], flat[left]
                if np.isfinite(energy):
                    ranked.append((energy, left, right))
    seen = {board.tobytes() for _, board in candidates}
    result = list(candidates)
    for energy, left, right in sorted(ranked):
        proposed = flat.copy()
        proposed[left], proposed[right] = proposed[right], proposed[left]
        key = proposed.tobytes()
        if key not in seen:
            seen.add(key)
            result.append(("swap", proposed.reshape(base.shape)))
            if len(result) - len(candidates) == limit:
                break
    return result


def _slot_arrays(board):
    padded = np.pad(board, 1, constant_values=-1)
    neighbors = np.stack([padded[:-2, 1:-1], padded[1:-1, 2:],
                          padded[2:, 1:-1], padded[1:-1, :-2]], axis=-1)
    return board.reshape(-1), neighbors.reshape(-1, 4)


def rerank(net, state, proposals, static="fixed", mode="sum"):
    """Compare layouts by the sum of predicted hole scores. No labels or search here."""
    import torch
    if not proposals:
        return None
    start = time.perf_counter()
    size = proposals[0][1].size
    device = state.scores[static].device
    slots = [_slot_arrays(board) for _, board in proposals]
    ids = torch.as_tensor(np.concatenate([x[0] for x in slots]), device=device)
    neighbors = torch.as_tensor(np.concatenate([x[1] for x in slots]), device=device)
    with torch.inference_mode():
        parts = [net.score_context(state, ids[i:i+512], neighbors[i:i+512],
                                   static=static, mode=mode)
                 for i in range(0, len(ids), 512)]
        scores = torch.cat(parts).reshape(-1, size).sum(1).cpu().numpy()
    valid = np.isfinite(scores)
    if not valid.any():
        return None
    chosen = int(np.argmax(np.where(valid, scores, -np.inf)))
    return dict(status="ok", variant=proposals[chosen][0], pieces=_as_pieces(proposals[chosen][1]),
                chosen_index=chosen, candidate_count=len(proposals), slot_score=float(scores[chosen]),
                scoring_seconds=time.perf_counter()-start)


def local_accuracy(sample, positions, scores):
    """Correct neighbor (top-1) over every directed reference edge, missing = miss."""
    a, b = np.asarray(sample["a"]), np.asarray(sample["b"])
    owners = np.concatenate([a, b])
    partners = np.concatenate([b, a]) // 4
    order = np.lexsort((partners, -np.tile(scores, 2), owners))
    owners_sorted = owners[order]
    best = order[np.r_[True, owners_sorted[1:] != owners_sorted[:-1]]] if len(order) else order
    expected = positions[owners[best] // 4] + DIRECTIONS[owners[best] % 4]
    hits = int(np.all(positions[partners[best]] == expected, axis=1).sum())
    grid = int(len(positions) ** 0.5)
    queries = 4 * grid * (grid - 1)
    return dict(top1=hits/queries, hits=hits, expected_queries=queries)
