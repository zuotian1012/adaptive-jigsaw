"""Ablatable fixed-orientation decoder, independent of puzzle answers and past predictions."""
from data20 import *
import time
from solver17 import learned,native,reason,asm,repair
from common17 import _energy
from beam20 import beam
from itertools import product
EPS=1e-7
WIDTH=32
def legal(b,k):
 if b is None:return False
 g=len(b)
 if b.shape!=(g,g) or g*g!=len(k) or not np.array_equal(np.sort(b.ravel()),np.arange(g*g)):return False
 s=k[b].astype(int)
 for d,edge in enumerate([b[0],b[:,-1],b[-1],b[:,0]]):
  if np.count_nonzero(k[:,d]==2)!=g or not (k[edge,d]==2).all():return False
 return bool((s[:,:-1,1]+s[:,1:,3]==1).all() and (s[:-1,:,2]+s[1:,:,0]==1).all())
def best(items,c,k):
 chosen=None;cost=float('inf')
 for b in items:
  if b is None:continue
  v=_energy(b,c)
  if v+1e-9<cost and legal(b,k):chosen=b;cost=v
 return chosen
def initial(z):
 k=z['k'];c=learned(z);rel=reason.relative_costs(c)
 b,comp=asm(k,rel)
 if not legal(b,k):b=None
 try:gap,conflicts=reason.inspect(b,c,k)
 except (ValueError,KeyError):gap,conflicts=None,[]
 # All risk estimates below depend on the quick scorer only. No template or pixel reinspection.
 flat=(k==2);g=int(len(k)**.5);a=np.partition(rel,1,axis=-1)[:,:,:2]
 ok=np.isfinite(a[:,:,1]);marg=a[ok,1]-a[ok,0];low=a[np.isfinite(a[:,:,0]),0]
 if not len(marg):marg=np.array([0.])
 if not len(low):low=np.array([0.])
 mx=0 if b is None else max(rel[1,b[:,:-1],b[:,1:]].max(),rel[2,b[:-1],b[1:]].max())
 mismatch=np.abs((k[:,:2]==0).sum(0)-(k[:,2:]==1).sum(0)).sum()
 x=np.array([g/16,b is not None,np.log1p(comp-1),np.log1p(gap or 0),np.log1p(len(conflicts)),np.log1p(np.abs(flat.sum(0)-g).sum()),
       np.log1p(mismatch),np.log1p(mx),*np.log1p(np.quantile(low,[.5,.9,.99,1.])),*np.log1p(np.quantile(marg,[0,.01,.1,.5])),
       (marg<.2).mean(),(low>.5).mean()],float)
 assert np.isfinite(x).all()
 diag=dict(components=int(comp),gap=None if gap is None else float(gap),conflicts=len(conflicts),x=x.tolist(),
           trigger=bool(b is None or gap is None or gap>=EPS))
 return k,rel,b,diag
def timed(fn,times,label):
 t=time.perf_counter();v=fn();times[label]=round((time.perf_counter()-t)*1000,4);return v
def pool(k,c,base,tag,times,trace,width=WIDTH):
 # Independent proposals for the factorial ablation; the same scores select all of them.
 a={'quick':base}
 def loops():
  h=reason.verify_routes(c,k)
  return asm(k,h)[0]
 a['loop']=timed(loops,times,tag+'_loop')
 for name,w,rot in [('narrow',1,0),('beam',width,0),('reverse',width,2)]:
  a[name],trace[tag+'_'+name]=timed(lambda:beam(k,c,w,rot,True),times,tag+'_'+name)
 for name,b in a.items():
  if b is not None:assert legal(b,k),(tag,name)
 return a
def variants(k,c,p,tag,times):
 t=time.perf_counter()
 bk=p['quick']
 ans=dict(quick=bk,narrow=p['narrow'],beam=p['beam'],reverse=p['reverse'])
 seen={}
 for l,b in product([0,1],repeat=2):
  choices=[bk]+([p['loop']] if l else [])+([p['beam'],p['reverse']] if b else [])
  top=best(choices,c,k)
  ans[f'L{l}B{b}S0']=top
  if top is not None:
   raw=top.tobytes()
   if raw not in seen:seen[raw]=repair(top,k,c)
   after=seen[raw]
   assert legal(after,k) and _energy(after,c)<=_energy(top,c)+1e-6
  else:after=None
  ans[f'L{l}B{b}S1']=after
 times[tag+'_selection_all_ms']=round(1000*(time.perf_counter()-t),4)
 return {tag+'_'+n:b for n,b in ans.items()}
def analyze(z,force=False):
 assert 'pos' not in z
 times={};trace={};start=time.perf_counter()
 k,c,b,diag=timed(lambda:initial(z),times,'first')
 boards={'fast':b}
 if force or diag['trigger']:
  ga=pool(k,c,b,'gate',times,trace)
  boards.update(variants(k,c,ga,'gate',times))
  kt=z['kt'];same=np.array_equal(kt,k)
  if same:
   gc=c;ta=ga
   boards.update({'shape_'+n[5:]:board for n,board in boards.items() if n.startswith('gate_')})
  else:
   gc=reason.relative_costs(learned(z,True))
   tb=timed(lambda:asm(kt,gc)[0],times,'shape_first')
   ta=pool(kt,gc,tb,'shape',times,trace)
   boards.update(variants(kt,gc,ta,'shape',times))
  pc=timed(lambda:reason.relative_costs(native(z)),times,'contour')
  mc=pc+.4*gc
  pix=timed(lambda:asm(kt,pc)[0],times,'pixel_first')
  mb=timed(lambda:asm(kt,mc)[0],times,'mix_first')
  ma=pool(kt,mc,mb,'mix',times,trace)
  boards.update(variants(kt,mc,ma,'mix',times))
  boards['pixel']=pix
  # Retain alternative boards, then compare under the same contour+Gate objective.
  def choose():
   alt=[boards['mix_L1B1S1'],boards['shape_L1B1S1'],boards['gate_L1B1S1'],pix]
   first=best(alt,mc,kt)
   if first is None:return boards['gate_L1B1S1']
   return repair(first,kt,mc)
  boards['joint']=timed(choose,times,'joint_select')
  diag['changed_edges']=int((k!=kt).sum())
 else:
  boards.update({method:b for method in ALL})
 # Store unique layouts only. A failed solver is explicit, not dropped.
 lookup={};layouts=[];codes={}
 assert set(boards)==set(ALL)
 for name,board in boards.items():
  if board is None:codes[name]=-1;continue
  raw=np.asarray(board,dtype=np.int32).tobytes()
  if raw not in lookup:
   lookup[raw]=len(layouts);layouts.append(board.tolist())
  codes[name]=lookup[raw]
 times['ablation_ms']=round((time.perf_counter()-start)*1000,4)
 return dict(layout_sha=str(z['sha']),weights=DIGEST,codes=codes,boards=layouts,diag=diag,traces=trace,ms=times)
ALL=['fast','pixel','joint']+[tag+'_'+v for tag in ['gate','shape','mix'] for v in ['quick','narrow','beam','reverse']+[f'L{i}B{j}S{k}' for i,j,k in product([0,1],repeat=3)]]
def board(pred,name):
 idx=pred['codes'][name]
 return None if idx<0 else np.asarray(pred['boards'][idx])

