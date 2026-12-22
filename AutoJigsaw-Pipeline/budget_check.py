"""Source-disjoint timing calibration, replay on remaining sources only."""
from study import rows,ref,read,save,key,em
import numpy as np
data={key(r):r for r in rows(ref/'test_final.csv') if int(r['trigger'])}
profile={r['id']:max(0,float(r['full_including_initial_ms'])-float(r['initial_ms'])) for r in rows(ref/'profile.csv')}
rank=read(ref/'test_rankings.json')
scores=rank['independent_scores']
def gain(k):
    return em(data[k],'joint_undo')-em(data[k],'fast')
sources=sorted({r['source'] for r in data.values()})
out=[]
for seed in range(100):
    rng=np.random.default_rng(41017+seed)
    train=set(rng.permutation(sources)[:len(sources)//2])
    pool=[k for k,r in data.items() if r['source'] not in train]
    def median(g):
        a=[profile[k] for k,r in data.items() if r['source'] in train and r['grid']==g]
        return np.median(a) if a else np.median([profile[k] for k in data if k not in pool])
    med={g:median(g) for g in ('4','8','16')}
    cost=lambda k:max(.001,med[data[k]['grid']])
    orders={m:[k for k in rank['orders'][m] if k in pool] for m in ('benefit','hybrid','conflict')}
    orders['cost']=sorted(pool,key=lambda k:-scores[k][-1]/cost(k))
    orders['cheap']=sorted(rng.permutation(pool),key=cost)
    orders['short_first']=sorted(pool,key=lambda k:(cost(k),-scores[k][-1]))
    orders['grid_hybrid']=sorted(orders['hybrid'],key=lambda k:int(data[k]['grid']))
    orders['grid_conflict']=sorted(orders['conflict'],key=lambda k:int(data[k]['grid']))
    orders['rule_cost']=sorted(orders['conflict'],key=lambda k:(int(data[k]['valid']),cost(k)))
    orders['tier_cost']=sorted(pool,key=lambda k:(int(data[k]['valid']),-scores[k][-1]/cost(k)))
    for pct in [5,10,25,50,75,100]:
        cap=sum(profile[k] for k in pool)*pct/100+1e-6
        row=dict(seed=seed,pct=pct,n=len(pool))
        for m,v in orders.items():
            row[m]=sum(gain(k) for k,t in zip(v,np.cumsum([profile[k] for k in v])) if t<=cap)
        out.append(row)
save('timing_splits.csv',out)
for pct in [5,10,25,50,75,100]:
    a=[r for r in out if r['pct']==pct]
    print(pct,{k:round(np.mean([r[k] for r in a]),2) for k in orders},sum(r['cost']>r['benefit'] for r in a))
