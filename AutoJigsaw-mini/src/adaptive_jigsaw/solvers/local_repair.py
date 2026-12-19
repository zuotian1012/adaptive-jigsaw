"""Optional finite local repair of a legal grid using only seam costs."""
import time
import numpy as np

def improve(pieces,costs,kinds,max_passes=8):
    started=time.perf_counter();n=len(kinds);g=int(n**.5)
    if len(pieces)!=n:return dict(pieces=pieces,swaps=0,seconds=time.perf_counter()-started,eligible=False)
    minr=min(p['row'] for p in pieces);minc=min(p['col'] for p in pieces);board=np.full((g,g),-1,int)
    for p in pieces:
        r,c=p['row']-minr,p['col']-minc
        if not(0<=r<g and 0<=c<g) or board[r,c]>=0:return dict(pieces=pieces,swaps=0,seconds=time.perf_counter()-started,eligible=False)
        board[r,c]=int(p['piece_id'])
    positions=np.zeros((n,2),int)
    for r in range(g):
        for c in range(g):positions[board[r,c]]=[r,c]
    pairs=[(a,b) for a in range(n) for b in range(a+1,n) if np.array_equal(kinds[a],kinds[b])]
    def local_energy(a,b):
        edges=set()
        for i in [a,b]:
            r,c=positions[i]
            for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                rr,cc=r+dr,c+dc
                if 0<=rr<g and 0<=cc<g:edges.add(tuple(sorted(((int(r),int(c)),(int(rr),int(cc))))))
        result=0.
        for (r,c),(rr,cc) in edges:
            side=2 if rr>r else 1;v=costs[side,board[r,c],board[rr,cc]]
            result+=float(v) if np.isfinite(v) else 1e6
        return result
    def swap(a,b):
        ra,ca=positions[a];rb,cb=positions[b];board[ra,ca],board[rb,cb]=b,a;positions[[a,b]]=positions[[b,a]]
    swaps=0
    for _ in range(max_passes):
        best=None;gain=1e-8
        for a,b in pairs:
            old=local_energy(a,b);swap(a,b);new=local_energy(a,b);swap(a,b)
            if old-new>gain:gain=old-new;best=a,b
        if best is None:break
        swap(*best);swaps+=1
    rotation={int(p['piece_id']):p.get('rotation_quarters') for p in pieces}
    result=[dict(piece_id=str(i),row=int(positions[i,0]+minr),col=int(positions[i,1]+minc),rotation_quarters=rotation[i]) for i in range(n)]
    return dict(pieces=result,swaps=swaps,seconds=time.perf_counter()-started,eligible=True)
