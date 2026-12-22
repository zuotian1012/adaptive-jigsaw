from rotation import *
from torch import nn
torch.manual_seed(1221)
rng=np.random.default_rng(1221)
train=read(old/'data/train8.json')
assert all(a['split']=='train' for a in train)
assert not {r['source'] for r in train}&{r['source'] for r in spec}
def features(x,t):
 n=len(t)*4
 idx=(np.arange(4)[None,:]-t[:,None])%4+4*np.arange(len(t))[:,None]
 f=torch.tensor(x['strips'].reshape(n,4,64,3)[idx.ravel(),:3,3:-3],device='cuda').float()
 mats=[]
 for p in (f[:,0],f.mean(1),1.5*f[:,0]-.5*f[:,1]):
  for h in (p,p[:,1:]-p[:,:-1]):
   b=h.flip(1) if h is p else -h.flip(1)
   mats.append(torch.log1p(torch.cdist(h.flatten(1),b.flatten(1),p=1)/h[0].numel()*100))
 return torch.stack(mats,2)
def xy(F,u,v):
 return torch.cat([F[u,v],torch.eye(4,device='cuda')[u%4],torch.eye(4,device='cuda')[v%4]],1)
data=[[],[]];labels=[]
for i in range(8):
 with np.load(old/f'runs/verifier/train{i}.npz') as d:x=dict(d)
 b=x['board'].astype(int)
 assert legal(b,x['kinds'])
 a=np.r_[4*b[:,:-1].ravel()+1,4*b[:-1].ravel()+2]
 c=np.r_[4*b[:,1:].ravel()+3,4*b[1:].ravel()]
 u,v=np.r_[a,c],np.r_[c,a]
 k=x['kinds'].ravel()
 neg=np.array([rng.choice(np.flatnonzero((k==1-k[j])&(np.arange(len(k))%4==r%4)&(np.arange(len(k))!=r)&(np.arange(len(k))//4!=j//4)),4) for j,r in zip(u,v)])
 U=np.repeat(u,5);V=np.c_[v,neg].ravel()
 labels.extend([1.,0.,0.,0.,0.]*len(u))
 for j,t in enumerate([np.zeros(64,int),rng.integers(4,size=64)]):
  def rot(q):return torch.tensor(4*(q//4)+(q%4+t[q//4])%4,device='cuda')
  data[j].append(xy(features(x,t),rot(U),rot(V)))
y=torch.tensor(labels,device='cuda')
heads=[]
for j in range(2):
 torch.manual_seed(1221)
 h=nn.Sequential(nn.Linear(14,24),nn.ReLU(),nn.Linear(24,1)).cuda()
 opt=torch.optim.Adam(h.parameters(),lr=.01)
 X=torch.cat(data[j])
 for epoch in range(180):
  loss=nn.functional.binary_cross_entropy_with_logits(h(X).flatten(),y)
  opt.zero_grad();loss.backward();opt.step()
 print(j,float(loss));heads.append(h.eval())
 torch.save(h.state_dict(),root/f'study/turn{j}.pt')
net=dict(models())['100%']
with torch.inference_mode(),(root/'study/turn.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('source grid mode joint position angle complete'.split())
 for i,(s,g,x) in enumerate(samples()):
  t=np.random.default_rng(41017+int(hashlib.sha256(s.encode()).hexdigest()[:8],16)+g).integers(4,size=g*g)
  k,_,avg=costs(net,x,t)
  F=features(x,t)
  u,v=torch.tensor(np.array(np.where(np.isfinite(avg))),device='cuda')
  for name,h in zip(['control','rotated'],heads):
   mat=torch.zeros_like(F[:,:,0])
   mat[u,v]=nn.functional.softplus(-h(xy(F,u,v)).flatten())
   c=avg+.05*((mat+mat.T)/2).cpu().numpy()
   board=solve(k,c,g,True)
   w.writerow([s,g,name,*metrics(board,x['positions'],t,g)])
  f.flush()
  if i%25==0:print(i)
