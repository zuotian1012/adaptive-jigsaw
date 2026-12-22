"""Deterministic beam search. Coordinates, rotations and neighbours use N,E,S,W order."""
from functools import lru_cache
import numpy as np
@lru_cache(None)
def topology(g,turn):
 cells=np.arange(g*g).reshape(g,g)
 path=[]
 for h in range((g+1)//2):
  q=np.rot90(cells,turn)[h:g-h,h:g-h]
  if len(q)==1:path.append(int(q[0,0]));break
  path.extend(np.concatenate((q[0,:-1],q[:-1,-1],q[-1,:0:-1],q[:0:-1,0])).tolist())
 assert len(set(path))==g*g
 seen=set();plan=[]
 for i in path:
  y,x=divmod(i,g)
  ring=(y==0,x==g-1,y==g-1,x==0)
  near=[((d+2)%4,j) for d,j in enumerate((i-g,i+1,i+g,i-1)) if not ring[d] and j in seen]
  plan.append((i,ring,near));seen.add(i)
 return plan
def beam(k,c,width,turn=0,track=False):
 # A partial state contains a set of unique tile IDs and its occupied cells.
 # Incremental cost includes every already placed neighbour, each seam once.
 n=len(k);g=int(n**.5);assert g*g==n and width>=1
 flat=k==2
 info=dict(steps=0,expanded=0,peak=0)
 if (flat.sum(0)!=g).any():return None,info
 legal={}
 board=np.full((1,n),-1,np.int16);used=np.zeros((1,n),bool)
 score=np.zeros(1,float)
 plan=topology(g,turn)
 if track:info['prefix_changes']=[]
 for i,ring,near in plan:
  if ring not in legal:legal[ring]=~np.all(flat==ring,axis=1)
  val=np.broadcast_to(score[:,None],(len(board),n)).copy()
  for d,j in near: val+=c[d,board[:,j]]
  val[used|legal[ring]]=np.inf
  flatcost=val.ravel();ok=np.flatnonzero(np.isfinite(flatcost))
  info['expanded']+=len(ok)
  if not len(ok):return None,info
  if len(ok)>width:
   # Keep stable, deterministic ties (parent rank, then piece ID).
   z=flatcost[ok];threshold=np.partition(z,width-1)[width-1]
   first=ok[z<threshold];tied=ok[z==threshold][:width-len(first)]
   ok=np.concatenate((first,tied))
  ok=ok[np.argsort(flatcost[ok],kind='stable')]
  idx,piece=np.divmod(ok,n)
  if track and idx[0]!=0:info['prefix_changes'].append([info['steps'],int(idx[0])])
  board=board[idx];used=used[idx]
  board[:,i]=piece;used[np.arange(len(idx)),piece]=True
  score=flatcost[ok];info['steps']+=1
  info['peak']=max(info['peak'],len(idx))
 b=board[0].reshape(g,g).astype(int)
 total=c[1,b[:,:-1],b[:,1:]].sum()+c[2,b[:-1],b[1:]].sum()
 assert abs(score[0]-total)<1e-6 and np.all(used[0])
 return b,info

