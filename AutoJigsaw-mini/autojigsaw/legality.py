"""Project an invalid fixed-orientation prediction onto a grid permutation."""
from math import isqrt

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve


def as_board(pieces, size):
    """Validate IDs and integer coordinates up to a single translation."""
    if len(pieces) != size * size:
        return None
    ids = {str(i): i for i in range(size * size)}
    for p in pieces:
        if (not isinstance(p, dict) or type(p.get("piece_id")) is not str
                or p["piece_id"] not in ids or type(p.get("row")) is not int
                or type(p.get("col")) is not int or p.get("rotation_quarters") != 0):
            return None
    top = min(p["row"] for p in pieces)
    left = min(p["col"] for p in pieces)
    board = np.full((size, size), -1, dtype=int)
    for p in pieces:
        r, c = p["row"] - top, p["col"] - left
        i = ids.pop(p["piece_id"], None)
        if i is None or r >= size or c >= size or board[r, c] != -1:
            return None
        board[r, c] = i
    return board


def _estimate(border, costs, size, confidence=None):
    """Infer coordinates from one-to-one horizontal and vertical seam matches.

    Reweight inconsistent displacements to limit the effect of false matches.
    """
    n = len(border)
    edges = []
    for side, step in [(1, (0, 1)), (2, (1, 0))]:
        src = np.flatnonzero(~border[:, side])
        dst = np.flatnonzero(~border[:, (side+2) % 4])
        matrix = costs[side][np.ix_(src, dst)].copy()
        for s in ((0, 2) if side == 1 else (1, 3)):
            matrix += 2 * (border[src, s, None] != border[dst, s])
        i, j = linear_sum_assignment(matrix)
        edges.extend((a, b, *step) for a, b in zip(src[i], dst[j]) if a != b)
    if not edges:
        return np.full((n, 2), (size-1)/2)
    a, b, dy, dx = np.array(edges).T
    m = len(a)
    incidence = coo_matrix((np.tile([-1., 1.], m),
                           (np.repeat(np.arange(m), 2), np.column_stack((a,b)).ravel())),
                          shape=(m, n)).tocsr()
    # When enabled, both endpoints must favour a seam to anchor it more strongly.
    prior = (np.ones(m) if confidence is None else 1 + 4 * confidence[1+dy, a, b])
    coords = []
    for low, high, delta in [(0, 2, dy), (3, 1, dx)]:
        anchor = (border[:, low] | border[:, high]).astype(float)
        target = (size-1) * border[:, high]
        weights = prior
        for _ in range(6):
            lhs = incidence.T @ diags(weights)
            pos = spsolve(lhs @ incidence + diags(anchor + 1e-5),
                           lhs @ delta + target + 1e-5 * (size-1)/2)
            weights = prior / np.maximum(.05, np.abs(incidence @ pos - delta))
        coords.append(pos)
    return np.column_stack(coords)


def repair_board(pieces, kinds, table, *, confidence=None):
    """Enforce a bijection. Edge classes are noisy, so penalize disagreements."""
    n = len(kinds)
    size = isqrt(n)
    if n != size**2 or n == 0:
        raise ValueError("Expected square piece set")
    cells = np.indices((size, size)).reshape(2, n).T
    r, c = cells.T
    frame = np.column_stack((r == 0, c == size-1, r == size-1, c == 0))
    border = kinds == 2
    penalty = (frame[:, None] != border).sum(2)
    finite = table[np.isfinite(table)]
    if finite.size:
        low, high = finite.min(), finite.max()
        costs = np.where(np.isfinite(table), (table-low)/max(high-low, 1e-8), 2.)
    else:
        costs = np.full_like(table, 2., dtype=float)
    estimates = [_estimate(border, costs, size, confidence)]
    # A displaced but coherent layout can retain useful local structure.
    raw = {p["piece_id"]: (p["row"], p["col"]) for p in pieces
           if isinstance(p, dict) and isinstance(p.get("piece_id"), str)
           and type(p.get("row")) is int and type(p.get("col")) is int}
    if set(raw) == set(map(str, range(n))):
        xy = np.array([raw[str(i)] for i in range(n)], dtype=float)
        estimates.append(xy - np.median(xy, axis=0) + (size-1)/2)

    def energy(board):
        grid = board.reshape(size, size)
        return (costs[1, grid[:, :-1], grid[:, 1:]].sum()
                + costs[2, grid[:-1], grid[1:]].sum()
                + 2 * penalty[np.arange(n), board].sum())

    best, best_cost = None, np.inf
    for xy in estimates:
        distance = np.abs(cells[:, None] - xy).sum(2)
        _, board = linear_sum_assignment(distance + (2*size+1)*penalty)
        # Same-colour cells never touch. Holding the other colour fixed makes
        # each assignment exact for the sum of the incident seam costs.
        for _ in range(8):
            changed = False
            for parity in (0, 1):
                slots = np.flatnonzero((r+c) % 2 == parity)
                available = board[slots]
                values = 2. * penalty[np.ix_(slots, available)]
                for side, step in enumerate((-size, 1, size, -1)):
                    active = ~frame[slots, side]
                    other = board[slots[active] + step]
                    values[active] += costs[side, available, other[:, None]]
                rows, cols = linear_sum_assignment(values)
                if values[rows, cols].sum() < values.trace() - 1e-9:
                    board[slots] = available[cols]
                    changed = True
            if not changed:
                break
        total = energy(board)
        if total < best_cost:
            best, best_cost = board.reshape(size, size), total
    conflicts = (~np.isfinite(table[1, best[:, :-1], best[:, 1:]])).sum()
    conflicts += (~np.isfinite(table[2, best[:-1], best[1:]])).sum()
    return best, dict(border_mismatches=int(penalty[np.arange(n), best.ravel()].sum()),
                      incompatible_seams=int(conflicts))
