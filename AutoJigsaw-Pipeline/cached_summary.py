from study import out,rows,save
import numpy as np
a=rows(out/'cached.csv')
assert len(set((r['model'],r['source'],r['grid']) for r in a))==len(a)==1632
table=[]
for grid in ('all','4','8','16'):
    groups={}
    for m in ('pilot','half','chosen'):
        b=[r for r in a if r['model']==m and grid in ('all',r['grid'])]
        groups[m]={(r['source'],r['grid']):(int(r['fast'])==int(r['grid'])**2,int(r['search'])==int(r['grid'])**2) for r in b}
        assert groups[m].keys()==groups['pilot'].keys()
        x,y=np.array(list(groups[m].values()),int).T
        table.append(dict(model=m,grid=grid,n=len(b),fast=x.sum(),search=y.sum(),rescued=sum(y>x),lost=sum(y<x),trigger=sum(int(r['trigger']) for r in b),gain_pp=round(100*np.mean(y-x),3)))
        print(*table[-1].values())
    if grid=='all':
        sources=sorted(set(s for s,g in groups['pilot']))
        n=len(sources)
        draws=np.random.default_rng(41017).integers(n,size=(10000,n))
        counts=np.array([sum(s==src for s,g in groups['pilot']) for src in sources])
        effects={}
        for m,records in groups.items():
            d=np.array([sum(int(y)-int(x) for (s,g),(x,y) in records.items() if s==src) for src in sources])
            effects[m]=100*d[draws].sum(1)/counts[draws].sum(1)
        for name,v in list(effects.items())+[('pilot-half',effects['pilot']-effects['half']),('half-chosen',effects['half']-effects['chosen'])]:
            print(name,np.round(np.percentile(v,[2.5,97.5]),3))
save('cached_summary.csv',table)
