"""E4: identify weak cells, lift their pieces and solve bounded subproblems."""
from functools import lru_cache
from itertools import permutations
from math import isqrt
from time import perf_counter

import numpy as np

from .cycles import affinities
from .legality import as_board
from .reciprocal import mutual_confidence


@lru_cache(maxsize=12)
def _orders(count, swaps_only):
    identity = tuple(range(count))
    # Identity is first, so ties keep the input assignment.
    return np.asarray([p for p in permutations(identity) if not swaps_only or
                       sum(a != b for a,b in zip(p,identity)) <= 2])


def _grid(size):
    cells = np.arange(size*size).reshape(size,size)
    left, top = cells[:,:-1].ravel(), cells[:-1,:].ravel()
    edges = (np.repeat([1,2],len(left)), np.r_[left,top], np.r_[left+1,top+size])
    a = cells[:-1,:-1].ravel()
    squares = np.stack((a,a+1,a+size,a+size+1))
    r,c = np.divmod(cells.ravel(),size)
    frame = np.column_stack((r==0,c==size-1,r==size-1,c==0))
    return edges,squares,frame


def _support(ids, fit):
    a,b,c,d = ids
    return fit[1,a,b]*fit[2,b,d]*fit[2,a,c]*fit[1,c,d]


def _regions(flat, grid, fit, mutual, border, use_cycles=True):
    """Propose local patches and groups linked by displaced best neighbours."""
    (side,i,j),squares,frame = grid
    n = len(flat)
    size = isqrt(n)
    weakness = 1-fit[side,flat[i],flat[j]]
    risk = np.count_nonzero(border[flat]!=frame,axis=1).astype(float)
    for cells in (i,j):
        np.add.at(risk,cells,weakness)
    if use_cycles:
        loop_loss = 1-_support(flat[squares],fit)
        for cells in squares:
            np.add.at(risk,cells,loop_loss/4)
    ranked = np.argsort(-risk,kind="stable")
    if risk[ranked[0]] < .25:
        return []
    location = np.argsort(flat)
    rr,cc = np.divmod(np.arange(n),size)
    patches = {}
    def add(indices):
        key = tuple(sorted(dict.fromkeys(map(int,indices)))[:6])
        if len(key)>=2:
            patches[key] = None
    add(ranked[:6])
    for pos in ranked[:8]:
        if risk[pos] < .25:
            break
        dist = abs(rr-rr[pos])+abs(cc-cc[pos])
        nearby = ranked[dist[ranked]<=2]
        add(nearby[:6])
        # A neighbour may strongly prefer a piece currently far from this patch.
        linked = [pos]
        for d,step in enumerate((-size,1,size,-1)):
            if frame[pos,d]:
                continue
            neighbour = flat[pos+step]
            scores = mutual[(d+2)%4,neighbour]
            if scores.max()>0:
                linked.append(location[scores.argmax()])
        add(list(dict.fromkeys(linked + list(ranked[:6])))[:6])
    return list(patches)


def _search(flat, slots, grid, border, costs, fit, scale, missing_cost, swaps_only, use_cycles=True):
    """Evaluate only incident seams and squares, including fixed exterior cells."""
    edges,squares,frame = grid
    active = np.zeros(len(flat),bool)
    active[slots] = True
    side,i,j = edges
    incident = active[i] | active[j]
    side,i,j = (x[incident] for x in edges)
    loops = squares[:,active[squares].any(axis=0)]
    orders = _orders(len(slots),swaps_only)
    values = flat[slots][orders]
    mismatches = np.count_nonzero(border[values]!=frame[slots],axis=(1,2))
    keep = mismatches<=mismatches[0]
    values,mismatches = values[keep],mismatches[keep]
    if len(values)==1:
        return None
    candidates = np.tile(flat,(len(values),1))
    candidates[:,slots] = values
    seams = costs[side,candidates[:,i],candidates[:,j]]
    bad = ~np.isfinite(seams)
    conflicts = bad.sum(1)
    support = (_support(candidates[:,loops].transpose(1,0,2),fit).sum(1)
               if use_cycles else np.zeros(len(candidates)))
    energy = np.where(bad,missing_cost,seams).sum(1) + scale*(mismatches-support)
    # Require more than a numerical tie, and no new net geometry conflicts.
    ok = (conflicts<=conflicts[0]) & (energy<energy[0]-.25*scale)
    if use_cycles:
        ok &= support>support[0]+.05
    if not ok.any():
        return None
    best = int(np.argmin(np.where(ok,energy,np.inf)))
    return candidates[best],float(energy[0]-energy[best]),float(support[best]-support[0])


def rebuild(e3, kinds, table, *, swaps_only=False, max_rounds=4, use_mutual=True, use_cycles=True):
    """Freeze all but up to six cells, commit the best gain, then re-localize."""
    from .assembly import _as_pieces
    if e3["status"]!="ok":
        return e3
    start = perf_counter()
    size = isqrt(len(kinds))
    board = as_board(e3["pieces"],size)
    if board is None or size*size!=len(kinds):
        raise ValueError("E4 requires a complete E3 permutation")
    flat = board.ravel()
    mutual,scale = mutual_confidence(table, enabled=use_mutual)
    fit = affinities(table,scale)
    costs = table-scale*mutual
    finite = table[np.isfinite(table)]
    missing_cost = (float(finite.max()) if finite.size else 0.)+scale
    grid,border = _grid(size),kinds==2
    moves = []
    tried = 0
    for _ in range(max_rounds):
        winner = None
        for patch in _regions(flat,grid,fit,mutual,border,use_cycles):
            tried += 1
            candidate = _search(flat,np.array(patch),grid,border,costs,fit,scale,missing_cost,swaps_only,use_cycles)
            if candidate is not None and (winner is None or candidate[1]>winner[1]):
                winner = candidate
        if winner is None:
            break
        new,gain,delta = winner
        changed = np.flatnonzero(new!=flat)
        moves.append(dict(cells=np.column_stack(np.divmod(changed,size)).tolist(),
                          before=flat[changed].tolist(),after=new[changed].tolist(),
                          energy_gain=gain,support_gain=delta))
        flat = new
    return dict(status="ok",pieces=_as_pieces(flat.reshape(size,size)),
                variant="swaps" if swaps_only else "rebuild",
                rebuild=dict(regions=tried,moves=moves,seconds=perf_counter()-start))
