"""Input-only relative compatibility and bounded beam extension of border-first assembly."""
import time
import numpy as np
from scipy.special import logsumexp

def relative_costs(costs,temperature=1.):
    logits=-costs/temperature
    norm=logsumexp(logits,axis=2,keepdims=True)
    with np.errstate(invalid='ignore'):direct=norm-logits
    direct[~np.isfinite(costs)]=np.inf
    out=np.empty_like(costs)
    for side in range(4):out[side]=(direct[side]+direct[(side+2)%4].T)/2
    return out

def beam_solve(kinds,costs,width=8,branch=4,seconds=10,fixed_order=False):
    started=time.perf_counter();n=len(kinds);g=int(n**.5)
    permitted=[];neighbors=[]
    for pos in range(n):
        r,c=divmod(pos,g);wanted=np.array([r==0,c==g-1,r==g-1,c==0]);permitted.append(np.all((kinds==2)==wanted,axis=1))
        neighbors.append([(side,(r+dr)*g+c+dc) for side,(dr,dc) in enumerate([(-1,0),(0,1),(1,0),(0,-1)]) if 0<=r+dr<g and 0<=c+dc<g])
    permitted=np.asarray(permitted);start=(g-1)*g
    starts=np.flatnonzero(permitted[start]);states=[]
    for ident in starts:
        board=np.full(n,-1,np.int16);board[start]=ident;used=np.zeros(n,bool);used[ident]=True;states.append((0.,board,used))
    placement_order=[r*g for r in range(g-1,-1,-1)]+list(range(1,g))+[r*g+g-1 for r in range(1,g)]+[(g-1)*g+c for c in range(g-2,0,-1)]+[r*g+c for r in range(1,g-1) for c in range(1,g-1)]
    nodes=0
    for step in range(1,n):
        if time.perf_counter()-started>seconds:break
        expanded=[]
        for total,board,used in states:
            frontier=[]
            for pos in ([placement_order[step]] if fixed_order else np.flatnonzero(board<0)):
                ns=[(side,int(board[q])) for side,q in neighbors[pos] if board[q]>=0]
                if ns:frontier.append((pos,ns))
            border=[v for v in frontier if len(neighbors[v[0]])<4]
            if border:frontier=border
            maxcount=max((len(v[1]) for v in frontier),default=0)
            choices=[]
            for pos,ns in frontier:
                if len(ns)!=maxcount:continue
                valid=permitted[pos]&~used;ii=np.flatnonzero(valid)
                if not len(ii):continue
                vals=sum(costs[side,ii,other] for side,other in ns)
                keep=np.isfinite(vals);ii=ii[keep];vals=vals[keep]
                if not len(ii):continue
                order=np.argsort(vals,kind='stable');ii=ii[order];vals=vals[order]
                # Most constrained location, then strongest relative preference.
                gap=vals[1]-vals[0] if len(vals)>1 else 1e6
                choices.append((len(ii)==1,float(gap),-float(vals[0]),-pos,pos,ii,vals))
            if not choices:continue
            chosen=max(choices,key=lambda v:v[:4]);pos,ii,vals=chosen[4:]
            for ident,value in zip(ii[:branch],vals[:branch]):
                new=board.copy();new[pos]=ident;newused=used.copy();newused[ident]=True
                expanded.append((total+float(value),new,newused));nodes+=1
        if not expanded:states=[];break
        expanded.sort(key=lambda s:s[0]);unique=[];seen=set()
        for state in expanded:
            key=state[1].tobytes()
            if key not in seen:unique.append(state);seen.add(key)
            if len(unique)>=width:break
        states=unique
    complete=[s for s in states if np.all(s[1]>=0)]
    if not complete:return dict(status='solve_failed',pieces=[],error='Beam budget exhausted or no feasible grid',solve_seconds=time.perf_counter()-started,nodes=nodes)
    total,board,_=min(complete,key=lambda s:s[0])
    # This discrete extension never physically rotates input pieces.
    return dict(status='ok',pieces=[dict(piece_id=str(int(p)),row=i//g,col=i%g,rotation_quarters=0) for i,p in enumerate(board)],error=None,solve_seconds=time.perf_counter()-started,nodes=nodes,energy=total)


