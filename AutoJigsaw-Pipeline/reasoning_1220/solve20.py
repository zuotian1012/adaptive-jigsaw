"""Predict directly from a single fixed-orientation JigShape layout. No predictions or answer keys as input."""
from engine20 import *
from undo20 import undo
from io import BytesIO
import argparse
def load_model():
 from common17 import torch,prepare_templates,JigsawNetwork
 prepare_templates(read(SRC/'train.json'),[])
 net=JigsawNetwork().eval()
 net.load_state_dict(torch.load(WEIGHT,weights_only=True,map_location='cpu')['network_state'])
 return net
def image_features(net,buf,g):
 from common17 import torch,extract_layout,reobserve
 from features17 import native as sample_contour
 with torch.inference_mode():
  x,geo=extract_layout(BytesIO(buf),g)
  z=dict(k=geo['kinds'],a=x['a'],b=x['b'],gate=-net.score_static(x).scores['gate'].numpy(),sha=hashlib.sha256(buf).hexdigest())
 def rescan():
  rgb,zones,_=reobserve.cells(BytesIO(buf),g)
  kt,_=reobserve.infer_types(zones,reobserve.templates(g)[0],g)
  z.update(kt=kt.astype('int8'),native=sample_contour(rgb,g,kt))
  if not np.array_equal(z['k'],kt):
   with torch.inference_mode():
    x,_,_=reobserve.reconstruct(BytesIO(buf),g)
    z.update(alt_a=x['a'],alt_b=x['b'],alt_gate=-net.score_static(x).scores['gate'].numpy())
 return z,rescan
def refine(k,c,b,trace,label):
 loop=asm(k,reason.verify_routes(c,k))[0]
 beams=[]
 for turn in [0,2]:
  t,info=beam(k,c,WIDTH,turn,True);beams.append(t)
  trace[label+'_beam_'+str(turn)]=info
 candidates=[b,loop,*beams]
 picked=best(candidates,c,k)
 version=repair(picked,k,c)
 return version
def augment(k,c,base,trace,label):
 dfs,t=undo(k,c);trace[label+'_dfs']=t
 decision=best([base,dfs],c,k)
 if decision is not None and np.array_equal(decision,dfs):decision=repair(decision,k,c)
 return decision
def decode(z,mode='joint_undo',rescan=None):
 assert 'pos' not in z
 k,c,b,diag=initial(z)
 trace={'quick':diag,'actions':['quick']}
 if mode=='fast' or not diag['trigger']:return b,trace
 if mode not in ('mix_quick','mix_undo'):
  gate=refine(k,c,b,trace,'gate')
  trace['actions'].append('search_original')
  gu=augment(k,c,gate,trace,'gate') if mode.endswith('_undo') else gate
  if mode.startswith('gate'):return gu,trace
 if rescan is not None:rescan()
 trace['actions'].append('rescan')
 kt=z['kt'];gc=reason.relative_costs(learned(z,True));pc=reason.relative_costs(native(z));mc=pc+.4*gc
 mb=asm(kt,mc)[0]
 if mode=='mix_quick':return mb,trace
 trace['actions'].append('search_rescanned')
 if mode=='mix_undo':return augment(kt,mc,refine(kt,mc,mb,trace,'mix'),trace,'mix'),trace
 shape=gate if np.array_equal(k,kt) else refine(kt,gc,asm(kt,gc)[0],trace,'shape')
 mix=refine(kt,mc,mb,trace,'mix')
 joint=best([mix,shape,gate,asm(kt,pc)[0]],mc,kt)
 joint=repair(joint,kt,mc) if joint is not None else gate
 if mode=='joint':return joint,trace
 mu=augment(kt,mc,mix,trace,'mix')
 final=best([joint,mu,gu],mc,kt)
 return final if final is not None else gu,trace
def solve(net,x,g,mode):
 t=time.perf_counter();z,recheck=image_features(net,x,g)
 b,trace=decode(z,mode,recheck)
 return {'grid':g,'method':mode,'layout_sha':z['sha'],'weights':DIGEST,'seconds':time.perf_counter()-t,
         'status':'solved_candidate' if b is not None else 'incomplete','board':None if b is None else b.tolist(),'trace':trace}
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('layout',type=Path);ap.add_argument('grid',type=int,choices=[4,8,16]);ap.add_argument('output',type=Path)
 ap.add_argument('--mode',choices=['fast','gate_undo','mix_quick','mix_undo','joint','joint_undo'],default='joint_undo')
 q=ap.parse_args()
 if q.output.exists():raise FileExistsError(q.output)
 a=solve(load_model(),q.layout.read_bytes(),q.grid,q.mode);save(q.output,a)
 print(a['status'],a['trace']['actions'],a['seconds'])



