"""Optional E2 inference: reciprocal best neighbours and two-sided margins."""
import time
from math import isqrt

import numpy as np

from .legality import as_board, repair_board


def mutual_confidence(table, *, enabled=True):
    """Return a symmetric confidence tensor and a robust cost unit.

    A row is one directed edge. Ties, empty rows and forced single choices
    provide no measured separation from a runner-up.
    """
    n = table.shape[1]
    if table.shape != (4, n, n) or n < 2:
        raise ValueError("Expected four directional tables with at least two pieces")
    top = np.partition(table, 1, axis=2)[:, :, :2]
    gap = np.zeros((4,n), dtype=float)
    np.subtract(top[:,:,1], top[:,:,0], out=gap, where=np.isfinite(top[:,:,1]))
    positive = gap[gap > 0]
    scale = float(np.median(positive)) if positive.size else 1.
    confidence = np.zeros(table.shape, dtype=float)
    if not enabled:
        return confidence, scale
    best = table.argmin(axis=2)
    for d in (1,2):
        opposite = (d+2)%4
        i = np.arange(n)
        j = best[d]
        mutual = (best[opposite,j] == i) & (i != j)
        i, j = i[mutual], j[mutual]
        margin = np.minimum(gap[d,i], gap[opposite,j])
        value = margin / (margin + scale)
        confidence[d,i,j] = value
        confidence[opposite,j,i] = value
    return confidence, scale


def _seams(board, table):
    return np.concatenate((table[1,board[:,:-1],board[:,1:]].ravel(),
                           table[2,board[:-1],board[1:]].ravel()))


def refine(result, kinds, table, candidates=(), *, use_confidence=True):
    """Score E1, alternative search boards and a new one-to-one projection.

    The control arm performs the same projection without a mutual bonus.
    Never add a geometry conflict to a previously conflict-free solution.
    """
    from .assembly import _as_pieces
    start = time.perf_counter()
    if result["status"] != "ok":
        return result
    size = isqrt(len(kinds))
    original = as_board(result["pieces"],size)
    if original is None:
        raise ValueError("E2 needs a legal E1 permutation")
    confidence, scale = mutual_confidence(table)
    active = confidence if use_confidence else None
    adjusted = table - scale * confidence if use_confidence else table
    frame = np.zeros((size,size,4),bool)
    frame[0,:,0] = frame[:,-1,1] = frame[-1,:,2] = frame[:,0,3] = True
    finite = table[np.isfinite(table)]
    high = float(finite.max()) if finite.size else 0.

    def evaluate(board):
        seams = _seams(board, adjusted)
        missing = ~np.isfinite(seams)
        borders = int(np.count_nonzero((kinds[board]==2)!=frame))
        loss = np.where(missing, high+scale, seams).sum() + borders*scale
        return borders, int(missing.sum()), float(loss)

    base = evaluate(original)
    best, stats, chosen = original, base, "e1"
    projected, _ = repair_board(result["pieces"], kinds, adjusted, confidence=active)
    for tag, board in [*candidates, ("projection", projected)]:
        if np.array_equal(board, original):
            continue
        if board.shape != original.shape or not np.array_equal(np.sort(board.ravel()),np.arange(len(kinds))):
            raise ValueError("Invalid E2 candidate")
        trial = evaluate(board)
        if trial[0] <= base[0] and trial[1] <= base[1] and trial[2] < stats[2]-1e-8:
            best, stats, chosen = board, trial, tag
    info = dict(enabled=use_confidence, choice=chosen, changed=chosen!="e1",
                mutual_pairs=int(np.count_nonzero(confidence)//2), scale=scale,
                support_before=float(_seams(original,confidence).sum()),
                support_after=float(_seams(best,confidence).sum()),
                energy_before=base[2], energy_after=stats[2],
                border_mismatches=stats[0], incompatible_seams=stats[1],
                seconds=time.perf_counter()-start)
    return dict(status="ok", pieces=_as_pieces(best), variant="reciprocal" if use_confidence else "control",
                reciprocal=info)
