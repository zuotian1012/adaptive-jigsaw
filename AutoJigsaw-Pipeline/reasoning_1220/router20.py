"""Learn failure risk and benefit, using first-pass observations only. Quotas are counts, not seconds."""
from data20 import *
from measure20 import location
import torch
from torch import nn
torch.set_num_threads(1)
torch.manual_seed(41017)
NAMES=['fast_fail','gate_undo','mix_quick','joint_undo']
def net():
 return nn.Sequential(nn.Linear(18,24),nn.ReLU(),nn.Linear(24,len(NAMES)))
def observe(split):
 pred=[read(location(split)/(key(r)+'.json')) for r in PARTS[split]]
 assert all(p['weights']==DIGEST for p in pred)
 x=torch.tensor([p['diag']['x'] for p in pred],dtype=torch.float32)
 return x,np.array([p['diag']['trigger'] for p in pred])
def labels(split):
 r=rows(OUT/(split+'_final.csv'))
 assert [key(v) for v in r]==[key(a) for a in PARTS[split]]
 em=lambda col:np.array([v[col]==v['n'] for v in r],bool)
 y=np.stack([~em('fast')]+[(~em('fast'))&em(col) for col in NAMES[1:]],axis=1)
 return y,em
def train(seed=41017):
 x,_=observe('fit')
 y,_=labels('fit');y=torch.tensor(y,dtype=torch.float32)
 mu=x.mean(0);sd=x.std(0).clamp_min(.06)
 pos=((len(x)-y.sum(0))/y.sum(0).clamp_min(1.)).sqrt()
 torch.manual_seed(seed);model=net()
 opt=torch.optim.AdamW(model.parameters(),lr=.012,weight_decay=.03)
 loss=nn.BCEWithLogitsLoss(pos_weight=pos)
 for step in range(120):
  value=loss(model((x-mu)/sd),y)
  opt.zero_grad();value.backward();opt.step()
 weights=dict(mu=mu,sd=sd,pos=pos,state=model.state_dict(),names=NAMES,digest=DIGEST)
 if seed==41017:torch.save(weights,OUT/'benefit.pt')
 print('train labels',len(x),y.sum(0).tolist(),flush=True)
 return weights
def scores(x,weights=None):
 a=weights if weights is not None else torch.load(OUT/'benefit.pt',map_location='cpu',weights_only=True)
 assert a['digest']==DIGEST and a['names']==NAMES
 model=net();model.load_state_dict(a['state']);model.eval()
 with torch.no_grad():return (model((x-a['mu'])/a['sd'])-a['pos'].log()).sigmoid().numpy()
def rankings(split):
 # Decisions are made before the scoring labels are opened.
 x,t=observe(split)
 p=scores(x)
 x=x.numpy()
 gap=x[:,3];conf=x[:,4]
 nope=x[:,1]==0
 rng=np.random.default_rng(41017)
 tie=rng.random(len(x))
 # Never spend review budget on a certified layout. Each ranking has the same candidate pool.
 def rank(values):return np.lexsort((tie,-values,~t))
 ordered=dict(gap=rank(nope.astype(float)*100+gap),conflict=rank(nope.astype(float)*100+conf),
              hardness=rank(nope.astype(float)*100+x[:,2]+x[:,4]),risk=rank(p[:,0]),benefit=rank(p[:,-1]))
 # Follow-up policy, after inspection of the first decision results. 
 ordered['hybrid']=np.lexsort((tie,np.where(nope,-p[:,-1],-conf),~nope,~t))
 save(OUT/(split+'_rankings.json'),dict(orders={k:[key(PARTS[split][i]) for i in order[:int(t.sum())]] for k,order in ordered.items()},
       independent_scores={key(r):s.tolist() for r,s in zip(PARTS[split],p)}))
 return t,ordered,p
def run(split):
 t,ordered,p=rankings(split)
 _,em=labels(split);fast=em('fast');full=em('joint_undo');n=len(fast)
 base=int(fast.sum());delta=full.astype(int)-fast.astype(int)
 assert np.all(delta[~t]==0)
 pool=np.where(t)[0]
 rng=np.random.default_rng(41017)
 trials=np.stack([rng.permutation(pool) for _ in range(1000)])
 rounds=[]
 for pct in [1,5,10,15,20,100]:
  b=min(len(pool),max(1,round(n*pct/100)))
  values=dict(percent=pct,reviewed=b,baseline=base)
  for k,order in ordered.items():
   ids=order[:b]
   values[k]=base+int(delta[ids].sum())
   values[k+'_wrong_edits']=int((delta[ids]<0).sum())
  vals=base+delta[trials[:,:b]].sum(1)
  values['random_eligible']=float(vals.mean())
  values['random_sd']=float(vals.std())
  values['random_all_expectation']=base+b/n*int(delta.sum())
  values['upper_bound']=base+int(np.sort(delta[pool])[::-1][:b].sum())
  rounds.append(values)
 # Secondary, exploratory action selection with fixed review quotas. 
 # Use cheaper alternatives if their predicted rescue score is within .02 of the best.
 outputs=np.stack([em(nm) for nm in NAMES[1:]],axis=1)
 choice=(p[:,1:]>=np.max(p[:,1:],axis=1,keepdims=True)-.02).argmax(1)
 for row in rounds:
  idx=ordered['benefit'][:row['reviewed']]
  row['choice']=base+int(outputs[idx,choice[idx]].sum())-int(fast[idx].sum())
  row['branches']=np.bincount(choice[idx],minlength=3).tolist()
 print(split,[(r['reviewed'],round(r['random_eligible'],1),r['gap'],r['risk'],r['benefit'],r['choice']) for r in rounds])
 save(OUT/(split+'_policy.json'),dict(eligible=len(pool),n=n,exact_all=int(full.sum()),runs=rounds))
if __name__=='__main__':
 for s in sys.argv[1:]:
  if s=='fit':train()
  else:run(s)



