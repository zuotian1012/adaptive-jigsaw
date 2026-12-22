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
us=[];vs=[];data=[[],[]];labels=[]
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
 us.append(U+256*i);vs.append(V+256*i);labels.extend([1.,0.,0.,0.,0.]*len(u))
 for j,t in enumerate([np.zeros(64,int),rng.integers(4,size=64)]):
  def rot(q):return torch.tensor(4*(q//4)+(q%4+t[q//4])%4,device='cuda')
  data[j].append(xy(features(x,t),rot(U),rot(V)))
Uids,Vids=[torch.tensor(np.concatenate(z),device='cuda') for z in [us,vs]]
# Same eight training images and sampler as train_turn.py
y=torch.tensor(labels,device='cuda')
x0,x1=map(torch.cat,data)
assert torch.allclose(x0[:,:6],x1[:,:6])
dest=root/'study/e6_plus'
dest.mkdir(exist_ok=True)
# Local edge ranking, with no help from the frozen CNN or search.
jobs=[]
for count in (2,4,8):
 for init in (1221,1222,1223):
  for method in ('plain','once','online','invariant'):
   torch.manual_seed(init)
   h=nn.Sequential(nn.Linear(14,24),nn.ReLU(),nn.Linear(24,1))
   opt=torch.optim.Adam(h.parameters(),lr=.01)
   n=count*224*5
   X=(x1 if method=='once' else x0)[:n].cpu().clone()
   Y=y[:n].cpu()
   if method=='invariant':X[:,6:]=0
   gen=torch.Generator().manual_seed(init)
   ids=torch.stack([Uids[:n],Vids[:n]],1).cpu()
   for epoch in range(180):
    if method=='online':
     t=torch.randint(4,(count*256//4,),generator=gen)
     X[:,6:]=torch.eye(4)[(ids%4+t[ids//4])%4].flatten(1)
    loss=nn.functional.binary_cross_entropy_with_logits(h(X).flatten(),Y)
    opt.zero_grad();loss.backward();opt.step()
   jobs.append((count,init,method,h.eval().cuda()))
 print('trained',count,flush=True)
with torch.inference_mode(),(dest/'local.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('source train_images init method seed hits total'.split())
 for s,g,x in samples():
  if g!=8:continue
  b=np.empty((8,8),int);b[tuple(x['positions'].T)]=np.arange(64)
  if not legal(b,x['kinds']):continue
  a=np.r_[4*b[:,:-1].ravel()+1,4*b[:-1].ravel()+2]
  c=np.r_[4*b[:,1:].ravel()+3,4*b[1:].ravel()]
  truth=np.full(256,-1);truth[a]=c;truth[c]=a
  k=x['kinds'].ravel()
  u,v=np.where((k[:,None]+k[None,:]==1)&(np.arange(256)[:,None]//4!=np.arange(256)[None,:]//4))
  U,V=torch.tensor(u,device='cuda'),torch.tensor(v,device='cuda')
  F=features(x,np.zeros(64,int))[U,V]
  target=torch.tensor(truth,device='cuda')
  scores=torch.full((256,256),-torch.inf,device='cuda')
  rows=[];hits=[]
  for seed in (0,41017,41018,41019):
   t=np.random.default_rng(seed+int(hashlib.sha256(s.encode()).hexdigest()[:8],16)+g).integers(4,size=64) if seed else np.zeros(64,int)
   sides=torch.tensor((np.arange(256)+t[np.arange(256)//4])%4,device='cuda')
   eye=torch.eye(4,device='cuda')
   X=torch.cat([F,eye[sides[U]],eye[sides[V]]],1)
   XI=X.clone();XI[:,6:]=0
   for count,init,m,h in jobs:
    scores[U,V]=h(XI if m=='invariant' else X).flatten()
    hits.append((scores.argmax(1)==target).sum())
    rows.append([s,count,init,m,seed])
  for row,z in zip(rows,torch.stack(hits).tolist()):w.writerow(row+[z,224])
  f.flush()

