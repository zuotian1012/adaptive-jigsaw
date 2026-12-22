"""Add reversible search to frozen candidate pools. Use original scores for Gate and contour+Gate for Mix."""
from engine20 import *
from measure20 import location
from undo20 import undo
def extend(z,pred):
 assert 'pos' not in z and pred['weights']==DIGEST and pred['layout_sha']==str(z['sha'])
 out={}; times={};trace={}
 def solve(tag,k,c,init):
  placed,info=timed(lambda:undo(k,c),times,tag+'_dfs')
  trace[tag]=info
  assert placed is None or legal(placed,k)
  single=placed if placed is not None and info['pop']==0 else None
  out[tag+'_path']=single
  out[tag+'_dfs']=placed
  for label,v in [('noundo',single),('undo',placed)]:
   pick=best([init,v],c,k)
   out[tag+'_'+label]=repair(pick,k,c) if pick is not None and np.array_equal(pick,v) else pick
  return out[tag+'_undo']
 k=z['k'];kt=z['kt']
 cg=reason.relative_costs(learned(z))
 cm=reason.relative_costs(native(z))+.4*reason.relative_costs(learned(z,True))
 g=solve('gate',k,cg,board(pred,'gate_L1B1S1'))
 m=solve('mix',kt,cm,board(pred,'mix_L1B1S1'))
 for mode in ['noundo','undo']:
  choice=best([board(pred,'joint'),out['mix_'+mode],out['gate_'+mode]],cm,kt)
  out['joint_'+mode]=choice if choice is not None else out['gate_'+mode]
 return dict(ms=times,traces=trace,weights=DIGEST,layout_sha=pred['layout_sha'],boards={n:v.tolist() if v is not None else None for n,v in out.items()})
def main(name):
 dest=OUT/'undo'/name;source=location(name)
 rows=PARTS[name];start=time.perf_counter();done=0
 for r in rows:
  f=dest/(key(r)+'.json')
  if f.exists():continue
  path=source/f.name
  if not path.exists():continue
  pred=read(path)
  if not pred['diag']['trigger'] and name not in ['dev','panel']:continue
  ext=extend(features(r),pred);save(f,ext);done+=1
  if done==1 or done%50==0:print(name,done,key(r),ext['traces'],round(time.perf_counter()-start,2))
 print('ready',name,len(list(dest.glob('*.json'))))
if __name__=='__main__':
 for split in sys.argv[1:]:main(split)

