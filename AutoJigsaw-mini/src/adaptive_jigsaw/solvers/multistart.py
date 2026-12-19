"""Experimental input-only multistart component search; frozen round6 untouched."""
import time
import numpy as np
from adaptive_jigsaw.solvers.accurate import accurate,model_input
from adaptive_jigsaw.neural_experiment import predict
from adaptive_jigsaw.features.seam import cost_tensor
from adaptive_jigsaw.solvers.confidence import relative_costs
from adaptive_jigsaw.solvers.component_search import assemble
from adaptive_jigsaw.solvers.region_search import region_solve
from adaptive_jigsaw.solvers.neural_zolver import board_energy
from adaptive_jigsaw.solvers.local_repair import improve

def multistart(data,checkpoint,initial=None,rounds=24):
 started=time.perf_counter();initial=accurate(data,checkpoint) if initial is None else initial
 n=len(data['kinds']);g=int(n**.5);x=model_input(data,checkpoint)['x'];raw=cost_tensor(data['identities'],-predict(x,checkpoint),n)
 best=dict(initial);energy=board_energy(best['pieces'],raw);attempts=[];seen=set()
 for j in range(rounds):
  temp=[.3,1.,3.][j%3];rel=relative_costs(raw,temp);r=assemble(data['kinds'],rel,seed=1701+j,jitter=0. if j<3 else [.05,.2,.5][(j//3)%3])
  options=[r]
  if r['status']!='ok':
   for group in sorted(r['groups'],key=lambda q:len(q['ids']),reverse=True)[:1]:
    lr,hr,lc,hc=group['limits']
    if len(group['ids'])<n//2 or (hr-lr+1)*(hc-lc+1)>2:continue
    for dy in range(lr,hr+1):
     for dx in range(lc,hc+1):
      b=np.full(n,-1);points=np.array(group['positions'])+[dy,dx];b[points[:,0]*g+points[:,1]]=group['ids'];key=b.tobytes()
      if key in seen:continue
      seen.add(key);options.append(region_solve(data['kinds'],rel,b,seconds=.75,max_nodes=2000))
  for q in options:
   e=board_energy(q['pieces'],raw)
   if e<energy-1e-6:best=dict(q);energy=e
  attempts.append(dict(round=j,energy=None if not np.isfinite(energy) else energy))
 if np.isfinite(energy):
  repair=improve(best['pieces'],raw,data['kinds'],max_passes=32);best['pieces']=repair['pieces'];best['energy']=board_energy(best['pieces'],raw)
 best['extra_seconds']=time.perf_counter()-started;best['restarts']=attempts
 return best
