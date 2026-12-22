from pathlib import Path
import pandas as pd,numpy as np
d=Path(__file__).parent/'study/e6_plus'
a=pd.read_csv(d/'local.csv')
assert len(a)==180*36*4 and not a.duplicated(['source','train_images','method','init','seed']).any()
a['rotated']=a.seed>0
a['acc']=100*a.hits/a.total
local=a.groupby(['train_images','method','rotated']).acc.mean().unstack()
local.columns=['upright','random']
local['gap']=local.random-local.upright
local.round(5).to_csv(d/'local_summary.csv')
print(local.round(3))
wide=a.query('train_images==8 and rotated').groupby(['source','method']).acc.mean().unstack()
for m in ['once','online','invariant']:
 delta=(wide[m]-wide.plain).values
 ci=np.quantile(np.random.default_rng(2312).choice(delta,(5000,len(delta))).mean(1),[.025,.975])
 print(m,delta.mean(),ci)
b=pd.read_csv(d/'cases.csv')
b['exact']=b.joint==b.grid**2
b['pa']=b.joint*100/b.grid**2
assert not b.duplicated(['source','grid','seed','method','weight']).any()
for f,mapping in [('turn',{'control':'plain','rotated':'once'}),('rotation',{'aug':'base'})]:
 old=pd.read_csv(d.parent/(f+'.csv'))
 old['method']=old['mode'].map(mapping)
 both=old.merge(b.query('seed==41017 and weight<=0.05'),on=['source','grid','method'])
 print(f,len(both),'joint differences',sum(both.joint_x!=both.joint_y),'exact differences',sum((both.joint_x==both.grid**2)!=(both.joint_y==both.grid**2)))
print(b.groupby(['seed','method','weight']).agg(n=('exact','size'),hit=('exact','sum'),PA=('pa','mean')).round(3))
if len(b)!=544*23:quit()
assert b.groupby(['method','seed','weight']).size().eq(544).all()
res=[]
for grid in [0,4,8,16]:
 c=b if not grid else b[b.grid==grid]
 for seed,part in c.groupby('seed'):
  p=part.pivot(index=['source','grid'],columns=['method','weight'],values='exact')
  for (m,w),t in p.items():
   ref=p[('base',0)]
   z=part[(part.method==m)&(part.weight==w)]
   res.append([grid,seed,m,w,len(t),t.sum(),100*t.mean(),z.pa.mean(),(t&~ref).sum(),(~t&ref).sum()])
r=pd.DataFrame(res,columns='grid seed method weight n solved EM joint_PA saved lost'.split())
r.round(5).to_csv(d/'summary.csv',index=False)
print(r.query('seed==41017 and weight<=0.05').to_string(index=False))
print('number changing across turns',b.query('weight<=0.05').groupby(['method','source','grid']).exact.nunique().gt(1).groupby(level=0).sum())

