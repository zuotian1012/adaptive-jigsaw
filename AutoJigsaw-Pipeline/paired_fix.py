from deterministic import *
from solver17 import learned
from intervention.injection import pair_list,gains
net=dict(models())['100%']
def choose(y,l,r,C,side=4):
 single,four=gains(y,l,r,C)
 v=four if side==4 else single[:,side]
 j=np.argmax(v)
 return j if v[j]>max(0.,np.partition(v,-2)[-2])+1e-6 else -1
def fix(y,k,G,N,side,vote):
 y=y.copy();l,r=pair_list(y,k)
 first=None;mid=None
 count=0
 for _ in range(16):
  j=choose(y,l,r,G,side)
  if j<0 or (vote==1 and j!=choose(y,l,r,N)):break
  if vote==2 and gains(y,l[j:j+1],r[j:j+1],N)[1][0]<=1e-6:break
  a,b=l[j],r[j];y[a],y[b]=y[b],y[a];count+=1
  if first is None:first=y.copy()
  if count==8:mid=y.copy()
 return y if first is None else first,y if mid is None else mid,y,count
with torch.inference_mode(),(root/'study/paired_fix.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('source grid pattern pairs method before once step8 final edits'.split())
 for i,(s,g,x) in enumerate(samples()):
  if g==4:continue
  k=x['kinds'];truth=np.argsort(x['positions'].astype(int)@[g,1])
  if not legal(truth.reshape(g,g),k):print('invalid',s,g);continue
  st=net.score_static({j:x[j] for j in ('a','b','patches','color','shape')})
  G=learned(dict(k=k,a=x['a'],b=x['b'],gate=-st.scores['gate'].cpu().numpy()))
  N=native(dict(kt=k,native=x['strips'][:,:,:3]*255))
  l,r=pair_list(truth,k);rng=np.random.default_rng(122100+i)
  for pattern in ['uniform','cluster']:
   dist=np.abs(np.indices((g,g)).reshape(2,-1)-rng.integers(g,size=(2,1))).sum(0)
   order=rng.random(len(l))
   if pattern=='cluster':order+=dist[l]+dist[r]
   used=set();pairs=[]
   for j in order.argsort():
    if l[j] in used or r[j] in used:continue
    pairs.append((l[j],r[j]));used.update(pairs[-1])
    if len(pairs)==8:break
   assert len(pairs)==8
   for q in [0,1,2,4,8]:
    if not q and pattern=='cluster':continue
    y=truth.copy()
    for a,b in pairs[:q]:y[a],y[b]=y[b],y[a]
    for j,name in enumerate(['N','E','S','W','four','agree','positive']):
     a,h,b,count=fix(y,k,G,N,min(j,4),max(0,j-4))
     w.writerow([s,g,pattern,q,name,*[int((z==truth).sum()) for z in (y,a,h,b)],count])
  f.flush()
  if i%25==0:print(i)


