"""E5: bounded, reversible multi-step search starting from a legal E4 board."""
from dataclasses import dataclass
from itertools import combinations
from math import isqrt
from time import perf_counter

import numpy as np

from .cycles import affinities
from .legality import as_board
from .reciprocal import mutual_confidence
from .rebuild import _grid, _support


@dataclass(frozen=True)
class Score:
    energy: float
    support: float
    borders: int
    conflicts: int

    def improves(self, baseline, use_cycles=True):
        return (self.borders <= baseline.borders and self.conflicts <= baseline.conflicts
                and self.energy < baseline.energy - .25
                and (not use_cycles or self.support > baseline.support + .05))


@dataclass
class State:
    board: np.ndarray
    score: Score
    path: tuple


class Problem:
    """All evidence comes from the frozen scorer and observed edge geometry."""
    def __init__(self, kinds, table, *, use_mutual=True, use_cycles=True):
        self.use_cycles = use_cycles
        self.size = isqrt(len(kinds))
        if self.size**2 != len(kinds) or self.size < 2 or table.shape != (4,len(kinds),len(kinds)):
            raise ValueError("Expected square grid with four edge tables")
        self.edges, self.squares, self.frame = _grid(self.size)
        self.border = kinds == 2
        mutual, scale = mutual_confidence(table, enabled=use_mutual)
        self.fit = affinities(table,scale)
        self.preferred = mutual.argmax(axis=2)
        self.preferred[mutual.max(axis=2)==0] = -1
        # Same energy as E3/E4 in units of a typical runner-up gap.
        self.costs = table/scale - mutual
        finite = table[np.isfinite(table)]
        self.missing = float(finite.max()/scale + 1) if finite.size else 1.

    def scores(self, boards):
        side,i,j = self.edges
        seams = self.costs[side,boards[:,i],boards[:,j]]
        bad = ~np.isfinite(seams)
        borders = np.count_nonzero(self.border[boards]!=self.frame,axis=(1,2))
        support = (_support(boards[:,self.squares].transpose(1,0,2),self.fit).sum(axis=1)
                   if self.use_cycles else np.zeros(len(boards)))
        energy = np.where(bad,self.missing,seams).sum(axis=1)+borders-support
        return [Score(float(e),float(s),int(b),int(c))
                for e,s,b,c in zip(energy,support,borders,bad.sum(1))]

    def observe(self, board):
        side,i,j = self.edges
        loss = 1-self.fit[side,board[i],board[j]]
        risk = np.count_nonzero(self.border[board]!=self.frame,axis=1).astype(float)
        for cells in (i,j):
            np.add.at(risk,cells,loss)
        if self.use_cycles:
            broken = 1-_support(board[self.squares],self.fit)
            for cells in self.squares:
                np.add.at(risk,cells,broken/4)
        return risk

    def proposals(self, board):
        """Recompute suspicious sites and likely displaced partners at each node."""
        risk = self.observe(board)
        if risk.max() < .25:
            return [], []
        ranked = np.argsort(-risk,kind="stable")
        hot = ranked[risk[ranked]>=.25][:12]
        location = np.argsort(board)
        size = self.size
        steps = (-size,1,size,-1)
        moves = {}
        for p in hot:
            partners = list(ranked[:12])
            for d,step in enumerate(steps):
                if self.frame[p,d]:
                    continue
                neighbour = board[p+step]
                back = (d+2)%4
                wanted = self.preferred[back,neighbour]
                if wanted>=0:
                    partners.append(location[wanted])
                partners.append(p+step)
            for q in partners:
                if p!=q:
                    moves[tuple(sorted((int(p),int(q))))] = "swap"
        for a,b,c in combinations(map(int,ranked[:8]),3):
            moves[a,b,c] = moves[a,c,b] = "rotate_three"
        # Move two coherent neighbouring pieces together, without rotating either.
        for d in (1,2):
            step = steps[d]
            anchors = np.flatnonzero(~self.frame[:,d])
            bond = self.fit[d,board[anchors],board[anchors+step]]
            priority = (risk[anchors]+risk[anchors+step])*bond
            starts = anchors[np.argsort(-priority,kind="stable")[:10]]
            for a,b in combinations(map(int,starts),2):
                if a+step!=b and b+step!=a:
                    moves[a,a+step,b,b+step] = "block_swap"
        boards = np.tile(board,(len(moves),1))
        for idx,(cells,kind) in enumerate(moves.items()):
            shift = 2 if kind=="block_swap" else 1
            boards[idx,list(cells)] = board[list(cells[shift:]+cells[:shift])]
        return boards,list(moves.values())


def _plan(problem, start, depth, width, allow_uphill):
    """Branch from retained states; only a fully verified state can replace start."""
    best = start
    beam = [start]
    seen = {start.board.tobytes()}
    trace = []
    for step in range(depth):
        pool = {}
        for parent in beam:
            boards,actions = problem.proposals(parent.board)
            if not actions:
                continue
            for board,action,score in zip(boards,actions,problem.scores(boards)):
                key = board.tobytes()
                if key in seen or key in pool:
                    continue
                if not allow_uphill and score.energy >= parent.score.energy-1e-8:
                    continue
                # Temporary conflicts are permitted only within the lookahead.
                if (score.borders > start.score.borders+2 or
                        score.conflicts > start.score.conflicts+2):
                    continue
                pool[key] = (board,action,score,parent)
        if not pool:
            break
        ranked = sorted(pool.values(),key=lambda x:x[2].energy)
        beam = []
        for board,action,score,parent in ranked:
            eligible = score.improves(start.score,problem.use_cycles) and score.energy < best.score.energy
            if len(beam)>=width and not eligible:
                continue
            changed = np.flatnonzero(parent.board!=board)
            move = dict(action=action,cells=np.column_stack(np.divmod(changed,problem.size)).tolist(),
                        before=parent.board[changed].tolist(),after=board[changed].tolist(),
                        energy=score.energy, support=score.support,
                        uphill=score.energy>parent.score.energy+1e-8)
            state = State(board.copy(),score,parent.path+(move,))
            if eligible:
                best = state
            if len(beam)<width:
                beam.append(state)
                seen.add(board.tobytes())
        trace.append(dict(step=step+1,unique_candidates=len(pool),retained=len(beam),
                          uphill=sum(s.path[-1]["uphill"] for s in beam),
                          best_energy=best.score.energy,frontier_energy=beam[0].score.energy))
    return best,trace,len(seen)


def plan(e4, kinds, table, *, depth=6, width=4, allow_uphill=True, use_mutual=True, use_cycles=True):
    from .assembly import _as_pieces
    if e4["status"]!="ok":
        return e4
    if depth<0 or width<1:
        raise ValueError("Depth must be nonnegative and width must be positive")
    t = perf_counter()
    problem = Problem(kinds,table,use_mutual=use_mutual,use_cycles=use_cycles)
    board = as_board(e4["pieces"],problem.size)
    if board is None:
        raise ValueError("E5 requires a legal E4 layout")
    start = State(board.ravel(),problem.scores(board.reshape(1,-1))[0],())
    best,trace,visited = _plan(problem,start,depth,width,allow_uphill)
    pieces = _as_pieces(best.board.reshape(board.shape))
    if as_board(pieces,problem.size) is None:
        raise RuntimeError("E5 violated the permutation invariant")
    info = dict(depth=depth,width=width,allow_uphill=allow_uphill,visited=visited,
                start=vars(start.score),final=vars(best.score),steps=trace,moves=list(best.path),
                rolled_back=len(trace)>len(best.path),seconds=perf_counter()-t)
    return dict(status="ok",pieces=pieces,variant="agent",agent=info)
