"""Paired checkpoint comparisons on the common cached validation subset."""
from study import out, rows, save, read, root
import numpy as np

models=list(read(root/'weights/separated/manifest.json'))
data=rows(out/'five.csv')
assert len(data)==544*5
tab={m:{(r['source'],int(r['grid'])):r for r in data if r['model']==m} for m in models}
keys=sorted(tab['100%'])
assert all(len(t)==544 and sorted(t)==keys for t in tab.values())
half={(r['source'],int(r['grid'])):r for r in rows(out/'cached.csv') if r['model']=='half'}
print('half mismatches',sum(any(half[k][f]!=tab['50.01%'][k][f] for f in ['fast','search']) for k in keys))
summary=[]
comparisons=[]
for grid in [0,4,8,16]:
    ids=[k for k in keys if not grid or k[1]==grid]
    _,group=np.unique([k[0] for k in ids],return_inverse=True)
    n=group.max()+1
    draw=np.random.default_rng(41017).integers(n,size=(10000,n))
    denom=np.bincount(group)[draw].sum(1)
    def interval(a):
        return np.round(np.percentile(100*np.bincount(group,weights=a)[draw].sum(1)/denom,[2.5,97.5]),2)
    def exact(m,f):
        return np.array([int(tab[m][k][f])==k[1]**2 for k in ids],int)
    full=exact('100%','fast')
    fullgain=exact('100%','search')-full
    for m in models:
        x,y=exact(m,'fast'),exact(m,'search')
        d=y-x
        lo,hi=interval(d)
        summary.append(dict(grid=grid or 'all',model=m,n=len(ids),fast=x.sum(),search=y.sum(),
            fast_pct=round(100*x.mean(),2),search_pct=round(100*y.mean(),2),
            gain_pp=round(100*d.mean(),2),low=lo,high=hi,rescued=sum(d>0),lost=sum(d<0),
            trigger=sum(int(tab[m][k]['trigger']) for k in ids)))
        for label,v in [('search_vs_full_fast',y-full),('gain_vs_full_gain',d-fullgain)]:
            lo,hi=interval(v)
            comparisons.append(dict(grid=grid or 'all',model=m,contrast=label,pp=round(100*v.mean(),2),low=lo,high=hi))
save('five_summary.csv',summary)
save('five_paired.csv',comparisons)
