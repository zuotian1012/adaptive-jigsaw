"""Budgeted forward-checking assembly. Inputs contain no target labels."""
import time
import numpy as np


def region_solve(kinds,costs,initial=None,seconds=2.,max_nodes=10000):
    started=time.perf_counter();n=len(kinds);g=int(n**.5);nodes=0;backtracks=0;timeout=False
    neighbors=[];domains=[]
    for pos in range(n):
        r,c=divmod(pos,g);wanted=np.array([r==0,c==g-1,r==g-1,c==0]);domains.append(np.all((kinds==2)==wanted,axis=1))
        neighbors.append([(s,(r+dr)*g+c+dc) for s,(dr,dc) in enumerate([(-1,0),(0,1),(1,0),(0,-1)]) if 0<=r+dr<g and 0<=c+dc<g])
    domains=np.asarray(domains);compatible=np.isfinite(costs);board=np.full(n,-1,int)
    def visit(board,domains,depth):
        nonlocal nodes,backtracks,timeout
        nodes+=1
        if nodes>max_nodes or time.perf_counter()-started>seconds:timeout=True;return None
        if depth==n:return board
        unfilled=np.flatnonzero(board<0);counts=domains[unfilled].sum(1)
        if np.any(counts==0):backtracks+=1;return None
        choices=[]
        for pos,count in zip(unfilled,counts):
            ns=[(side,board[q]) for side,q in neighbors[pos] if board[q]>=0]
            if not ns and count>1:continue
            ids=np.flatnonzero(domains[pos]);values=sum((costs[side,ids,other] for side,other in ns),np.zeros(len(ids)))
            order=np.argsort(values,kind='stable');ids=ids[order];values=values[order]
            gap=values[1]-values[0] if len(ids)>1 else 1e6
            choices.append(((count==1,len(ns),float(gap),-float(values[0]),-int(pos)),int(pos),ids))
        if not choices:
            pos=int(unfilled[counts.argmin()]);ids=np.flatnonzero(domains[pos])
        else:_,pos,ids=max(choices,key=lambda v:v[0])
        for ident in ids:
            newboard=board.copy();newboard[pos]=ident;newdomains=domains.copy();newdomains[:,ident]=False;newdomains[pos]=False;newdomains[pos,ident]=True
            for side,q in neighbors[pos]:
                if newboard[q]<0:newdomains[q]&=compatible[side,ident]
            # Every unused piece must still have a possible position (cheap Hall necessary condition).
            active=newboard<0;available=np.ones(n,bool);available[newboard[~active]]=False
            if not newdomains[active][:,available].any(0).all():continue
            solved=visit(newboard,newdomains,depth+1)
            if solved is not None:return solved
            if timeout:return None
        backtracks+=1;return None
    if initial is not None:
        board=np.asarray(initial,dtype=int).copy();used=board[board>=0];domains[:,used]=False
        for pos in np.flatnonzero(board>=0):
            ident=board[pos];domains[pos]=False;domains[pos,ident]=True
            for side,q in neighbors[pos]:
                if board[q]<0:domains[q]&=compatible[side,ident]
    result=visit(board,domains,int((board>=0).sum()))
    return dict(status='ok' if result is not None else 'solve_failed',pieces=[] if result is None else [dict(piece_id=str(int(p)),row=i//g,col=i%g,rotation_quarters=0) for i,p in enumerate(result)],solve_seconds=time.perf_counter()-started,nodes=nodes,backtracks=backtracks,error=None if result is not None else 'Constraint search budget exhausted or infeasible')
