"""Deterministic-budget swap annealing and checkerboard reassignment for layouts."""
import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment

@njit(cache=True)
def energy(board,costs,g):
    value=0.
    for p in range(len(board)):
        if p%g+1<g:value+=costs[1,board[p],board[p+1]]
        if p//g+1<g:value+=costs[2,board[p],board[p+g]]
    return value

@njit(cache=True)
def affected(board,costs,g,a,b):
    value=0.
    for p in (a,b):
        for side in range(4):
            q=p-g if side==0 else p+1 if side==1 else p+g if side==2 else p-1
            if (side==0 and p<g) or (side==1 and p%g==g-1) or (side==2 and p>=len(board)-g) or (side==3 and p%g==0):continue
            if p==b and q==a:continue
            value+=costs[side,board[p],board[q]]
    return value

@njit(cache=True)
def anneal(initial,costs,allowed,g,steps,seed,temperature):
    np.random.seed(seed);board=initial.copy();score=energy(board,costs,g);best=board.copy();bestscore=score;n=len(board)
    for step in range(steps):
        a=np.random.randint(n);b=np.random.randint(n)
        if a==b or not allowed[a,board[b]] or not allowed[b,board[a]]:continue
        before=affected(board,costs,g,a,b);board[a],board[b]=board[b],board[a];change=affected(board,costs,g,a,b)-before
        temp=temperature*(.005**(step/steps))
        if change<=0 or np.random.random()<np.exp(-change/temp):
            score+=change
            if score<bestscore-1e-7:bestscore=score;best=board.copy()
        else:board[a],board[b]=board[b],board[a]
    return best,bestscore

def refine(board,costs,kinds,restarts=8,steps=400000):
    n=len(board);g=int(n**.5);board=np.asarray(board,dtype=np.int64).copy();allowed=[]
    for p in range(n):
        r,c=divmod(p,g);want=np.array([r==0,c==g-1,r==g-1,c==0]);allowed.append(np.all((kinds==2)==want,axis=1))
    allowed=np.asarray(allowed);finite=costs[np.isfinite(costs)];scale=max(float(np.std(finite)),1e-5);work=np.where(np.isfinite(costs),costs,float(np.quantile(finite,.9))+scale)
    best=board.copy();bestscore=float(energy(best,work,g));history=[bestscore]
    def polish(current):
        for _ in range(8):
            changed=False
            for parity in [0,1]:
                positions=np.array([p for p in range(n) if (p//g+p%g)%2==parity]);ids=current[positions];values=np.zeros((len(positions),len(ids)))
                for j,p in enumerate(positions):
                    r,c=divmod(p,g)
                    for side,(dr,dc) in enumerate([(-1,0),(0,1),(1,0),(0,-1)]):
                        rr,cc=r+dr,c+dc
                        if 0<=rr<g and 0<=cc<g:values[j]+=work[side,ids,current[rr*g+cc]]
                    values[j,~allowed[p,ids]]=1e12
                _,columns=linear_sum_assignment(values);new=ids[columns]
                if not np.array_equal(new,current[positions]):changed=True;current[positions]=new
            if not changed:break
        return current
    for k in range(restarts):
        candidate,_=anneal(best,work,allowed,g,steps,20261102+k,scale*(.4 if k%2==0 else 1.))
        candidate=polish(candidate);score=float(energy(candidate,work,g))
        if score<bestscore:best,bestscore=candidate,score
        history.append(bestscore)
    return best,dict(energy=bestscore,history=history,steps=steps,restarts=restarts)
