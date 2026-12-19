"""Geometrically constrained component merging with multi-edge consistency."""
import time
import numpy as np


def assemble(kinds,costs,seed=0,jitter=0.,cutoff=float('inf'),cross_limit=float('inf')):
    started=time.perf_counter();n=len(kinds);g=int(n**.5);owner=np.arange(n);positions=np.zeros((n,2),int)
    members={i:[i] for i in range(n)};maps={i:{(0,0):i} for i in range(n)};limits={}
    for i in range(n):
        t=kinds[i];lr=0 if t[0]==2 else g-1 if t[2]==2 else 1;hr=0 if t[0]==2 else g-1 if t[2]==2 else g-2
        lc=0 if t[3]==2 else g-1 if t[1]==2 else 1;hc=0 if t[3]==2 else g-1 if t[1]==2 else g-2
        limits[i]=np.array([lr,hr,lc,hc])
    edges=[];scores=[]
    for side in [1,2]:
        aa,bb=np.where(np.isfinite(costs[side]));edges.extend(zip(aa,bb,[side]*len(aa)));scores.extend(costs[side,aa,bb])
    scores=np.asarray(scores)
    if jitter:scores=scores+np.random.default_rng(seed).normal(0,jitter,len(scores))
    order=np.argsort(scores,kind='stable');count=n
    for index in order:
        if scores[index]>cutoff:break
        a,b,side=edges[index];ra=int(owner[a]);rb=int(owner[b])
        if ra==rb:continue
        offset=positions[a]+np.array([0,1] if side==1 else [1,0])-positions[b]
        if len(members[ra])<len(members[rb]):ra,rb=rb,ra;offset=-offset
        dr,dc=map(int,offset);la=limits[ra];lb=limits[rb]-np.array([dr,dr,dc,dc]);merged=np.array([max(la[0],lb[0]),min(la[1],lb[1]),max(la[2],lb[2]),min(la[3],lb[3])])
        if merged[0]>merged[1] or merged[2]>merged[3]:continue
        shifted={(r+dr,c+dc):ident for (r,c),ident in maps[rb].items()};known=maps[ra]
        if any(point in known for point in shifted):continue
        valid=True
        for (r,c),ident in shifted.items():
            for s,(dy,dx) in enumerate([(-1,0),(0,1),(1,0),(0,-1)]):
                other=known.get((r+dy,c+dx))
                if other is not None and (not np.isfinite(costs[s,ident,other]) or costs[s,ident,other]>cross_limit):valid=False;break
            if not valid:break
        if not valid:continue
        ids=members.pop(rb);positions[ids]+=offset;owner[ids]=ra;members[ra].extend(ids);known.update(shifted);del maps[rb];del limits[rb];limits[ra]=merged;count-=1
        if count==1:break
    if count!=1:return dict(status='solve_failed',pieces=[],components=count,groups=[dict(ids=ids,positions=positions[ids].tolist(),limits=limits[key].tolist()) for key,ids in members.items()],solve_seconds=time.perf_counter()-started)
    points=positions-positions.min(0);return dict(status='ok',pieces=[dict(piece_id=str(i),row=int(r),col=int(c),rotation_quarters=0) for i,(r,c) in enumerate(points)],components=1,solve_seconds=time.perf_counter()-started)

