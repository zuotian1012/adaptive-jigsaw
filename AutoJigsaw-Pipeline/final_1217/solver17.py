from common17 import *
from common17 import _as_board,_energy
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
def load(r):
 with np.load(D/'obs'/(key(r)+'.npz'),allow_pickle=False) as z:return dict(z)
def truth(z):
 p=z['pos'];g=int(np.sqrt(len(p)));b=np.empty((g,g),int);b[p[:,0],p[:,1]]=np.arange(len(p));return b
def learned(z,alt=False,values=None):
 prefix='alt_' if alt and 'alt_gate' in z else ''
 k=z['kt' if alt else 'k'];n=len(k)
 a,b=z[prefix+'a'],z[prefix+'b']
 c=np.full((4,n,n),np.inf)
 c[a%4,a//4,b//4]=c[b%4,b//4,a//4]=z[prefix+'gate'] if values is None else values
 return reason.restrict(c,k)
def native(z):
 # Compare facing contour pixels and their linear continuation in image space.
 k=z['kt'];n=len(k);m=np.full((4,n,n),np.inf)
 for d in (1,2):
  e=(d+2)%4
  x=z['native'][:,d,:,3:-3].astype(float)
  y=z['native'][:,e,:,-4:2:-1].astype(float)
  for kind in [0,1]:
   left=np.where(k[:,d]==kind)[0];right=np.where(k[:,e]==1-kind)[0]
   if not len(left) or not len(right):continue
   a=x[left];b=y[right]
   def dist(p,q):return cdist(p.reshape(len(p),-1),q.reshape(len(q),-1),'sqeuclidean')/p.shape[1]/3
   direct=dist(a[:,0],b[:,0]);band=dist(a.mean(1),b.mean(1))
   continuation=dist(1.5*a[:,0]-.5*a[:,1],1.5*b[:,0]-.5*b[:,1])
   cost=3*np.log(.4+direct)+1.2*np.log(.4+band)+1.2*np.log(.4+continuation)
   m[d][np.ix_(left,right)]=cost
  np.fill_diagonal(m[d],np.inf);m[e]=m[d].T
 return reason.restrict(m,k)
def asm(k,c,seed=0,jitter=0.):
 res=reason.assemble(k,c,seed=seed,jitter=jitter)
 return _as_board(res['pieces'],int(len(k)**.5)),res['components']
def qsolve(z,values=None):
 k=z['k'];c=learned(z,values=values)
 rel=reason.relative_costs(c)
 board,comp=asm(k,rel)
 try:gap,conflicts=reason.inspect(board,c,k)
 except (ValueError,KeyError):gap,conflicts=None,[]
 return board,comp,gap,conflicts,c,rel
def diag(z,q):
 board,comp,gap,conflicts,c,r=q
 k=z['k'];n=len(k);g=np.sqrt(n)
 vals=np.partition(r,1,axis=-1)
 a=vals[:,:,0];b=vals[:,:,1]
 ok=np.isfinite(a)&np.isfinite(b);margin=b[ok]-a[ok]
 valid=a[np.isfinite(a)]
 cnt=[abs((k[:,i]==2).sum()-g) for i in range(4)]
 risk=0 if board is None else max(float(r[1,board[:,:-1],board[:,1:]].max()),float(r[2,board[:-1],board[1:]].max()))
 return [g/16,int(board is not None),np.log1p(comp-1),np.log1p(gap or 0),np.log1p(len(conflicts)),np.log1p(sum(cnt)),np.log1p((k!=z['kt']).sum()),np.log1p(risk),*np.log1p(np.quantile(valid,[.5,.9,.99,1.])),*np.log1p(np.quantile(margin,[0,.01,.1,.5])),float((margin<.2).mean()),float((valid>.5).mean())]
def pick(bs,c):
 pool=[b for b in bs if b is not None and np.isfinite(_energy(b,c))]
 return min(pool,key=lambda b:_energy(b,c)) if pool else None
def repair(b,k,c):
 # Reconsider all single swaps within the same edge signature, using exact energy deltas.
 if b is None:return None
 b=b.copy();g=len(b)
 for step in range(4):
  costs=np.zeros((g*g,g*g))
  for d,(dr,dc) in enumerate([(-1,0),(0,1),(1,0),(0,-1)]):
   y,x=np.indices(b.shape);y=y.ravel();x=x.ravel()
   ok=(y+dr>=0)&(y+dr<g)&(x+dc>=0)&(x+dc<g)
   costs[ok]+=c[d][:,b[y[ok]+dr,x[ok]+dc]].T
  ids=b.ravel()
  off=costs[:,ids];base=off.diagonal().copy()
  delta=off+off.T-base[:,None]-base[None,:]
  delta[~(k[ids][:,None,:]==k[ids][None,:,:]).all(2)]=np.inf
  u,v=np.unravel_index(np.argmin(delta),delta.shape)
  if delta[u,v]>=-1e-6:break
  old=_energy(b,c)
  ids[u],ids[v]=ids[v],ids[u]
  if _energy(b,c)>=old-1e-6:
   ids[u],ids[v]=ids[v],ids[u];break
 return b
def policy_options(z):
 # All four actions are evaluated for counterfactual supervision and comparison.
 t=time.perf_counter();q=qsolve(z);features=diag(z,q)
 b,comp,gap,conflicts,c,r=q
 t1=time.perf_counter()
 if b is not None and gap is not None and gap<1e-7:rev=b
 else:rev=pick([b,asm(z['k'],reason.verify_routes(r,z['k']))[0]],c)
 t2=time.perf_counter()
 k=z['kt'];p=native(z);rp=reason.relative_costs(p)
 pix=asm(k,rp)[0]
 t3=time.perf_counter()
 m=learned(z,True);rm=reason.relative_costs(m)
 mix=rp+.4*rm
 both=asm(k,mix)[0]
 candidates=[b,rev,pix,both]
 if both is None or pix is None or not np.array_equal(both,pix):
  candidates.extend([asm(k,reason.verify_routes(mix,k))[0],asm(k,rp+.12*rm)[0],asm(k,rm)[0]])
  if pick(candidates,mix) is None:
   for i in range(4):
    candidates.append(asm(k,mix,seed=i+31,jitter=.3+.4*i)[0])
 ans=repair(pick(candidates,mix),k,mix)
 t4=time.perf_counter()
 return [b,rev,pix,ans],features,[t1-t,t2-t,t1-t+t3-t2,t4-t],dict(comp=comp,gap=gap,conflicts=len(conflicts))
def evaluate(r):
 z=load(r);bs,x,t,q=policy_options(z)
 gt=truth(z);n=gt.size
 def edges(b):
  if b is None:return np.zeros((0,3),int)
  return np.concatenate([np.stack([b[:,:-1],np.ones_like(b[:,1:]),b[:,1:]],2).reshape(-1,3),np.stack([b[:-1],np.full_like(b[1:],2),b[1:]],2).reshape(-1,3)])
 a,d,b=edges(gt).T
 def missing(c):return int((~np.isfinite(c[d,a,b])).sum())
 return dict(x=list(map(float,x)),t=t,q=q,hits=[int(np.sum(b==gt)) if b is not None else 0 for b in bs],n=n,missing=[missing(learned(z)),missing(learned(z,True))],boards=[b.tolist() if b is not None else None for b in bs])
