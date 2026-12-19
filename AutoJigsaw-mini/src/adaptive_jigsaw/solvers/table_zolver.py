"""Zolver adapter using immutable precomputed costs and original assembly logic."""
import os,sys,types,contextlib,io,time
import numpy as np
from adaptive_jigsaw.config import ROOT

def _solve(data,costs,lookup_only=True,vectorized=True,bounded=False):
    sys.path.insert(0,str(ROOT/'third_party/Zolver'))
    import Puzzle.Puzzle as module
    from Puzzle.Edge import Edge
    from Puzzle.PuzzlePiece import PuzzlePiece
    from Puzzle.Enums import TypeEdge,directions
    from adaptive_jigsaw.matching.adaptive import upright_policy,tag_input_edges
    cls=module.Puzzle;pieces=[]
    for i in range(len(data['kinds'])):
        edges=[]
        for d in range(4):
            kind=TypeEdge(int(data['kinds'][i,d]));e=Edge(data['curves'][i,d].astype(int).copy(),np.zeros((64,3)),kind,kind==TypeEdge.BORDER,directions[d]);edges.append(e)
        p=PuzzlePiece(edges,{});p.source_id=str(i);pieces.append(p)
    puzzle=cls.__new__(cls);puzzle.pieces_=pieces;puzzle.border_pieces=[p for p in pieces if p.is_border];puzzle.non_border_pieces=[p for p in pieces if not p.is_border]
    puzzle.viewer=None;puzzle.green_=False;puzzle.connected_directions=[];puzzle.diff={};puzzle.edge_to_piece={e:p for p in pieces for e in p.edges_}
    puzzle.possible_dim=puzzle.compute_possible_size(len(pieces),len(puzzle.border_pieces));puzzle.extremum=(-1,-1,1,1)
    puzzle.log=lambda *a:None;puzzle.export_pieces=lambda *a,**k:None;puzzle.translate_puzzle=lambda:None
    tag_input_edges(puzzle);restore=upright_policy(puzzle)
    oldscore,oldstick=module.generated_edge_compute,module.stick_pieces
    def score(a,b):return float(costs[a.input_side,a.input_owner,b.input_owner])
    def stick(block,piece,edge,final_stick=False):return oldstick(block,piece,edge,final_stick=False)
    module.generated_edge_compute=score;module.stick_pieces=stick
    if lookup_only:
        def compute(self,left,diff,new,edge_connected=None):
            if edge_connected is not None:del diff[edge_connected]
            candidates=[e for p in left for e in p.edges_ if not e.connected]
            for e in new.edges_:
                for values in diff.values():values.pop(e,None)
                if not e.connected:diff[e]={b:score(b,e) for b in candidates if e.is_compatible(b)}
            return diff
        def add(self,left):
            candidates=[e for p in left for e in p.edges_ if not e.connected]
            for e,values in self.diff.items():values.update({b:score(b,e) for b in candidates if e.is_compatible(b)})
            return self.diff
        puzzle.compute_diffs=types.MethodType(compute,puzzle);puzzle.add_to_diffs=types.MethodType(add,puzzle)
    if vectorized:puzzle.best_diff=vector_best(puzzle,costs,bounded)
    from adaptive_jigsaw.solvers.zolver import _rotation
    initial={id(p):np.asarray([e.shape[-1]-e.shape[0] for e in p.edges_],dtype=float) for p in pieces}
    started=time.perf_counter()
    try:
        puzzle.solve_puzzle();status='ok';error=None
    except Exception as e:status='solve_failed';error=str(e)
    finally:module.generated_edge_compute=oldscore;module.stick_pieces=oldstick;restore()
    return dict(status=status,error=error,solve_seconds=time.perf_counter()-started,pieces=[dict(piece_id=p.source_id,row=int(-c[1]),col=int(c[0]),rotation_quarters=_rotation(p,initial,10)[0]) for c,p in puzzle.connected_directions])


def vector_best(puzzle,costs,bounded=False):
    """Vectorize Zolver's frontier scoring; optional explicit target-grid constraints."""
    from Puzzle.Enums import Strategy,TypePiece,directions
    from Puzzle.tuple_helper import corner_puzzle_alignment
    grid=int(round(len(puzzle.pieces_)**.5))
    def best(self,diff,connected,left):
        ids=np.asarray([int(p.source_id) for p in left]);types=np.asarray([[e.type.value for e in p.edges_] for p in left])
        occupied={c:p for c,p in connected};mnx,mny,mxx,mxy=self.extremum
        positions=[]
        for x in range(mnx,mxx+1):
            for y in range(mny,mxy+1):
                if (x,y) in occupied:continue
                if bounded and not(0<=x<grid and 0<=y<grid):continue
                neighbors=[(c,p) for c,p in connected if abs(c[0]-x)+abs(c[1]-y)==1]
                positions.append(((x,y),neighbors))
        levels=[1] if self.strategy==Strategy.BORDER else range(4,-1,-1)
        for level in levels:
            bestscore=float('inf');result=(None,None)
            for c,neighbors in positions:
                if self.strategy==Strategy.BORDER:
                    if not(len(neighbors)==1 or(len(neighbors)==2 and len(left)==1)):continue
                    neighbors=neighbors[:1]
                elif len(neighbors)!=level:continue
                if not neighbors:continue
                vals=np.zeros(len(left));last=None
                if bounded:
                    x,y=c;wanted=np.array([y==grid-1,x==grid-1,y==0,x==0]);vals[np.any((types==2)!=wanted,axis=1)]=np.inf
                for bc,bp in neighbors:
                    dx,dy=c[0]-bc[0],c[1]-bc[1];side={(0,1):0,(1,0):1,(0,-1):2,(-1,0):3}[(dx,dy)];opp=(side+2)%4
                    e=bp.edge_in_direction(directions[side]);es=[p.edge_in_direction(directions[opp]) for p in left]
                    valid=np.array([not e.connected and not z.connected and e.is_compatible(z) for z in es])
                    vals+=costs[side,int(bp.source_id),ids];vals[~valid]=np.inf;last=(e,es)
                if self.strategy==Strategy.BORDER:
                    for j,p in enumerate(left):
                        if p.type==TypePiece.ANGLE and(not corner_puzzle_alignment(c,self.corner_pos) or not self.corner_place_fit_size(c)):vals[j]=np.inf
                        if p.type==TypePiece.BORDER and self.is_edge_at_corner_place(c):vals[j]=np.inf
                        if not p.is_border_aligned(neighbors[0][1]):vals[j]=np.inf
                j=int(vals.argmin())
                if vals[j]<bestscore:bestscore=float(vals[j]);result=last[0],last[1][j]
            if result[0] is not None:return result
        if bounded:raise ValueError('No feasible bounded frontier move')
        if self.strategy==Strategy.BORDER:
            saved=self.strategy;self.strategy=Strategy.FILL
            try:return best(self,diff,connected,left)
            finally:self.strategy=saved
        choices=[(v,a,b) for a,ds in diff.items() for b,v in ds.items()]
        if not choices:raise ValueError('No frontier candidate')
        _,a,b=min(choices,key=lambda v:v[0]);return a,b
    return types.MethodType(best,puzzle)



def solve(data,costs,lookup_only=True,vectorized=True,bounded=False):
    started=time.perf_counter()
    try:return _solve(data,costs,lookup_only,vectorized,bounded)
    except Exception as e:return dict(status='solve_failed',error=f'{type(e).__name__}: {e}',pieces=[],solve_seconds=time.perf_counter()-started)
