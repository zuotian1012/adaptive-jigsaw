"""Budgeted depth-first search with reversible incremental costs (no clock cutoff)."""
from pathlib import Path
import os
os.environ['NUMBA_CACHE_DIR']=str(Path(__file__).parent/'jit_cache')
from numba import njit
import numpy as np
@njit(cache=True)
def _fill(cost,near,domain,steps,maxbranch):
 n=len(domain)
 # candidate costs to already occupied neighbours. Snapshots avoid Inf-Inf on rollback.
 acc=np.where(domain,0.,np.inf)
 snapshots=np.empty((n,4,n),np.float64)
 done=np.zeros(n,np.bool_)
 b=np.full(n,-1,np.int32);best=np.full(n,-1,np.int32)
 cnt=np.zeros(n,np.int32)
 order=np.zeros((n,maxbranch),np.int32);last=np.zeros(n,np.int32)
 target=np.zeros(n,np.int32)
 prefix=np.zeros(n+1,np.float64)
 bestv=np.inf
 pop=0;depth=0;push=0;complete=0;dead=0;peak=0;first=-1
 descend=True
 while push<steps:
  if descend:
   if depth==n:
    complete+=1
    if first<0:first=push
    if prefix[depth]<bestv:
     bestv=prefix[depth]
     best=b.copy()
    break # target a feasible layout; optional swaps performed outside
   # Select the cell with the most decisive current evidence. Corners start the search.
   win=-np.inf;pos=-1
   for i in range(n):
    if b[i]!=-1:continue
    degree=0
    for d in range(4):
     j=near[i,d]
     if j<0 or b[j]!=-1:degree+=1
    if degree==0:continue
    v1=np.inf;v2=np.inf
    for u in range(n):
     if done[u]:continue
     v=acc[i,u]
     if v<v1:v2=v1;v1=v
     elif v<v2:v2=v
    if not np.isfinite(v1):
     pos=-1;break
    quality=(1e6 if not np.isfinite(v2) else (v2-v1))+.25*degree-.02*v1
    if quality>win:win=quality;pos=i
   if pos<0:dead+=1;descend=False
   else:
    target[depth]=pos
    last[depth]=0
    ids=order[depth]
    val=np.full(maxbranch,np.inf)
    for u in range(n):
     if done[u]:continue
     v=acc[pos,u]
     if v>=val[-1]:continue
     j=maxbranch-1
     while j>0 and v<val[j-1]:
      val[j]=val[j-1];ids[j]=ids[j-1];j-=1
     val[j]=v;ids[j]=u
    count=0
    for j in range(maxbranch):
     if np.isfinite(val[j]):count+=1
    cnt[depth]=count
  if not descend:
   if depth==0:break
   depth-=1;pop+=1
   pos=target[depth];u=b[pos]
   done[u]=False;b[pos]=-1
   for d in range(4):
    j=near[pos,d]
    if j<0 or b[j]!=-1:continue
    acc[j,:]=snapshots[depth,d,:]
  if last[depth]==cnt[depth]:
   descend=False;continue
  pos=target[depth];u=order[depth,last[depth]]
  last[depth]+=1
  b[pos]=u;done[u]=True
  prefix[depth+1]=prefix[depth]+acc[pos,u]
  for d in range(4):
   j=near[pos,d]
   if j<0 or b[j]!=-1:continue
   snapshots[depth,d,:]=acc[j,:]
   for v in range(n):
    acc[j,v]+=cost[d,u,v]
  depth+=1;descend=True;push+=1
  if depth>peak:peak=depth
 if depth==n and complete==0:
  best=b.copy();bestv=prefix[depth];complete=1;first=push
 return best,bestv,push,pop,dead,peak,first
def undo(k,rel,budget=12,branches=5):
 n=len(k);g=int(n**.5); y,x=np.divmod(np.arange(n),g)
 edge=np.stack([y==0,x==g-1,y==g-1,x==0],1)
 nbr=np.arange(n)[:,None]+np.array([-g,1,g,-1]);nbr[edge]=-1
 domain=np.all(edge[:,None,:]==(k[None,:,:]==2),axis=2)
 if not np.all(domain.any(0)) or not np.all(domain.any(1)) or not np.all((k==2).sum(0)==g):
  return None,dict(reason='shape')
 b,v,push,pop,dead,peak,first=_fill(rel,nbr,domain,n*budget,branches)
 stats=dict(push=push,pop=pop,dead=dead,peak=peak,first=first)
 if not np.isfinite(v):return None,stats
 b=b.reshape(g,g).astype(int)
 assert len(np.unique(b))==n
 assert np.isclose(v,rel[1,b[:,:-1],b[:,1:]].sum()+rel[2,b[:-1],b[1:]].sum())
 return b,stats

