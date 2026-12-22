"""Repeat M5 initialization only. Shared CNN and frozen action table stay fixed."""
from router20 import *
samples={}
for split in ['dev','panel','test']:
 x,t=observe(split)
 _,em=labels(split)
 df=em('joint_undo').astype(int)-em('fast').astype(int)
 samples[split]=(x,t,df,int(em('fast').sum()))
res=[]
for seed in range(41017,41022):
 model=train(seed)
 for name,(x,t,d,base) in samples.items():
  p=scores(x,model)
  invalid=x[:,1].numpy()==0
  tie=np.random.default_rng(41017).random(len(x))
  order={'hybrid':np.lexsort((tie,np.where(invalid,-p[:,-1],-x[:,4].numpy()),~invalid,~t)),
         'risk':np.lexsort((tie,-p[:,0],~t)),'benefit':np.lexsort((tie,-p[:,-1],~t))}
  for pct in [5,10,15]:
   b=min(int(t.sum()),round(len(t)*pct/100))
   vals={k:base+int(d[o[:b]].sum()) for k,o in order.items()}
   res.append(dict(split=name,seed=seed,percent=pct,slots=b,**vals))
   if seed==41017:
    saved=next(v for v in read(OUT/(name+'_policy.json'))['runs'] if v['percent']==pct)
    assert all(saved[k]==v for k,v in vals.items())
writecsv(OUT/'seeds.csv',res)
for pct in [5,10,15]:
 for nm in ['risk','benefit','hybrid']:print(pct,nm,[v[nm] for v in res if v['split']=='test' and v['percent']==pct])

