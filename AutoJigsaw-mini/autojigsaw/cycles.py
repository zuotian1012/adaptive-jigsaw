"""E3: validate and propose layouts using four distinct pieces per 2x2 loop."""
from math import isqrt
from time import perf_counter

import numpy as np

from .legality import as_board, repair_board
from .reciprocal import mutual_confidence, _seams


def affinities(table, scale):
    """Relative fit of a seam to both endpoints' best possible neighbours."""
    minimum = table.min(axis=2)
    out = np.zeros_like(table, dtype=float)
    for d in (1, 2):
        back = (d + 2) % 4
        i, j = np.where(np.isfinite(table[d]))
        regret = table[d,i,j] - (minimum[d,i] + minimum[back,j]) / 2
        out[d,i,j] = out[back,j,i] = np.exp(-regret / scale)
    return out


def loop_support(fit, width=3):
    """Find A→B→D and A→C→D paths agreeing on D. Keep strongest loop per seam."""
    n = fit.shape[1]
    k = min(width, n)
    if k < 1:
        raise ValueError("Expected positive path width")
    right, down = fit[1], fit[2]
    east = np.argsort(-right, axis=1, kind="stable")[:, :k]
    south = np.argsort(-down, axis=1, kind="stable")[:, :k]
    a = np.arange(n)[:, None, None, None, None]
    b = east[:, :, None, None, None]
    c = south[:, None, :, None, None]
    via_b = south[east][:, :, None, :, None]
    via_c = east[south][:, None, :, None, :]
    # n*k**4 comparisons, no dense four-piece tensor.
    match = (via_b == via_c) & (via_b != a) & (b != c)
    match &= (a != b) & (a != c) & (b != via_b) & (c != via_c)
    a, ib, ic, idb, _ = np.where(match)
    b, c = east[a,ib], south[a,ic]
    d = south[b,idb]
    strength = right[a,b] * down[b,d] * down[a,c] * right[c,d]
    out = np.zeros_like(fit)
    for side, i, j in ((1,a,b), (2,b,d), (2,a,c), (1,c,d)):
        np.maximum.at(out[side], (i,j), strength)
    out[3] = out[1].T
    out[0] = out[2].T
    return out


def board_support(board, fit):
    """Only count cycles actually realized by the board, once per square."""
    a, b = board[:-1,:-1], board[:-1,1:]
    c, d = board[1:,:-1], board[1:,1:]
    return float((fit[1,a,b]*fit[2,b,d]*fit[2,a,c]*fit[1,c,d]).sum())


def refine_cycles(e1, e2, kinds, table, candidates=(), *, use_mutual=True):
    """Compare existing proposals, then add a loop-guided projection."""
    from .assembly import _as_pieces
    if e1["status"] != "ok":
        return e1
    start = perf_counter()
    n = len(kinds)
    size = isqrt(n)
    first, second = [as_board(r["pieces"],size) for r in (e1,e2)]
    if first is None or second is None:
        raise ValueError("E3 requires legal E1 and E2 permutations")
    mutual, scale = mutual_confidence(table, enabled=use_mutual)
    fit = affinities(table, scale)
    loops = loop_support(fit)
    # Boost edges with independent support even when the direct best is ambiguous.
    confidence = mutual + (1 - mutual)*loops
    projected, _ = repair_board(e1["pieces"], kinds, table-scale*confidence,
                                confidence=confidence)
    frame = np.zeros((size,size,4), bool)
    frame[0,:,0] = frame[:,-1,1] = frame[-1,:,2] = frame[:,0,3] = True
    finite = table[np.isfinite(table)]
    missing_cost = (float(finite.max()) if finite.size else 0.) + scale
    adjusted = table - scale*mutual

    def stats(board):
        edges = _seams(board, adjusted)
        bad = ~np.isfinite(edges)
        borders = int(np.count_nonzero((kinds[board]==2) != frame))
        support = board_support(board, fit)
        cost = float(np.where(bad, missing_cost, edges).sum() + scale*(borders-support))
        return dict(borders=borders, incompatible=int(bad.sum()), support=support, cost=cost)

    initial = stats(first)
    best, choice, selected = first, "e1", initial
    # An E2 change needs positive evidence from realized loops. Retain E1 on ties.
    def consider(tag, board):
        nonlocal best, choice, selected
        if np.array_equal(board,first):
            return
        if board.shape != first.shape or not np.array_equal(np.sort(board.ravel()),np.arange(n)):
            raise ValueError("Not a grid permutation")
        trial = stats(board)
        if (trial["borders"] <= initial["borders"] and trial["incompatible"] <= initial["incompatible"]
                and trial["support"] > initial["support"] + 1e-8
                and trial["cost"] < selected["cost"] - 1e-8):
            best, choice, selected = board, tag, trial

    consider("e2", second)
    e2_accepted = choice == "e2"
    for tag, board in candidates:
        consider(tag, board)
    consider("loop_projection", projected)
    info = dict(choice=choice, e2_accepted=e2_accepted, e1=initial, e2=stats(second),
                selected=selected, seconds=perf_counter()-start)
    return dict(status="ok", pieces=_as_pieces(best), variant="cycle", cycle=info)
