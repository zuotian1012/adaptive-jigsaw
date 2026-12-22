import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from pathlib import Path
import csv,json,numpy as np
W=Path(__file__).resolve().parent
with (W/'trials.csv').open(encoding='utf-8-sig') as f:records=list(csv.DictReader(f))
dirs=['north','east','south','west']
def summary(kind,grid):
    rows=[r for r in records if r['group']==kind and (grid==0 or int(r['grid'])==grid)]
    src=sorted({r['source'] for r in rows})
    rng=np.random.default_rng(20261220)
    boot=rng.multinomial(len(src),np.full(len(src),1/len(src)),size=10000)
    n=len(rows)//7
    def cut(m):
        z=[r for r in rows if r['method'] in (dirs if m=='one' else [m])]
        z=sorted(z,key=lambda r:(r['source'],int(r['grid']),r['method']))
        assert len(z)==n*(4 if m=='one' else 1)
        return z
    def agg(m,k):
        a=np.array([int(r[k]) for r in cut(m)]).reshape(n,-1)
        return a.mean(1)
    def ci(q):
        a=boot@q.reshape(len(src),-1).mean(1)/len(src)
        return np.percentile(a*100,[2.5,97.5]).round(3).tolist()
    vals=agg('one','exact')
    out={}
    for m in ['one',*dirs,'gate4','native4','agree4']:
        em=agg(m,'exact')
        rew=agg(m,'changed')
        harm=agg(m,'wrong_edit')
        count=int(rew.sum()*(4 if m=='one' else 1))
        out[m]=dict(exact=float(em.sum()),em=em.mean(),n=n,attempts=count,wrong_edits=int(harm.sum()*(4 if m=='one' else 1)),
          attempt_rate=rew.mean(),wrong_edit_rate=harm.mean(),ci=ci(em),delta_one=(em-vals).mean(),delta_one_ci=ci(em-vals),
          precision_given_edit=None if count==0 else (rew-harm).sum()/rew.sum())
    rms=[float(r['swap_rmse']) for r in cut('gate4') if r['swap_rmse']]
    return dict(methods=out,median_swap_rmse=float(np.median(rms)) if rms else None,median_candidates=float(np.median([int(r['candidate_count']) for r in cut('gate4')])))
stats={g:{k:summary(k,g)for k in ('clean','uniform','nearest')}for g in (0,8,16)}
for g in stats:
 for k in stats[g]:
  s=stats[g][k];print(g,k,s['median_swap_rmse'],s['median_candidates'])
  for m,z in s['methods'].items():
   if g==0 or m in ('one','gate4','native4','agree4'):
    print(m,z['exact'],z['attempts'],z['wrong_edits'],z['ci'],z['delta_one_ci'])
(W/'results.json').write_text(json.dumps(stats,indent=1))

