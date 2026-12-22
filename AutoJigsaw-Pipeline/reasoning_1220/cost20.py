"""Profiled replay. Prefix at each time budget, a single CPU run, no look-ahead to skip slow cases."""
from data20 import *
table={key(x):x for x in rows(OUT/'test_final.csv')}
profile={x['id']:x for x in rows(OUT/'profile.csv')}
assert table.keys()==profile.keys()
rank=read(OUT/'test_rankings.json')['orders']
quick=sum(float(p['initial_ms']) for p in profile.values())/1000
pool=rank['risk']
assert all(set(r)==set(pool) for r in rank.values())
cost=np.array([max(0,float(profile[k]['full_including_initial_ms'])-float(profile[k]['initial_ms']))/1000 for k in pool])
hit=lambda v,c:int(v[c]==v['n'])
base=sum(hit(v,'fast') for v in table.values())
delta=np.array([hit(table[k],'joint_undo')-hit(table[k],'fast') for k in pool])
invalid=np.array([table[k]['valid']=='0' for k in pool])
idx={k:i for i,k in enumerate(pool)}
orders={k:np.array([idx[t] for t in v]) for k,v in rank.items()}
rng=np.random.default_rng(41017)
def stats(v,b=None):
 if b:v=v[:b]
 return [len(v),int(delta[v].sum())+base,round(float(cost[v].sum()+quick),2),int(invalid[v].sum()),sum(int(table[pool[i]]['grid']=='16') for i in v)]
res=dict(fast_s=quick,extra_s=float(cost.sum()),fast_em=base,full_em=int(delta.sum())+base,by_count={},by_time={})
for n in [75,150,225,len(pool)]:
 res['by_count'][n]={nm:stats(o,n) for nm,o in orders.items()}
 means=[stats(np.lexsort((rng.random(len(pool)),~invalid)),n)[1] for i in range(1000)]
 res['by_count'][n]['invalid_first_random_mean']=float(np.mean(means))
for f in [.25,.5,.75,1.]:
 cap=f*cost.sum()+1e-8
 res['by_time'][f]={nm:stats(v[np.cumsum(cost[v])<=cap]) for nm,v in orders.items()}
save(OUT/'budget_profile.json',res)
print('base,extra,total',quick,cost.sum(),quick+cost.sum())
for s in [75,150,225]:print(s,res['by_count'][s])
for f in [.25,.5,.75]:print(f,res['by_time'][f])

