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
heads={}
for name in ('plain','once','online','invariant'):
 torch.manual_seed(1221)
 h=nn.Sequential(nn.Linear(14,24),nn.ReLU(),nn.Linear(24,1)).cuda()
 opt=torch.optim.Adam(h.parameters(),lr=.01)
 X=x1 if name=='once' else x0.clone()
 if name=='invariant':X[:,6:]=0
 gen=torch.Generator(device='cuda').manual_seed(1221)
 eye=torch.eye(4,device='cuda')
 for epoch in range(180):
  if name=='online':
   offsets=torch.randint(0,4,(8,64),generator=gen,device='cuda')
   for start,ids in [(6,Uids),(10,Vids)]:
    X[:,start:start+4]=eye[(ids%4+offsets.flatten()[ids//4])%4]
  loss=nn.functional.binary_cross_entropy_with_logits(h(X).flatten(),y)
  opt.zero_grad();loss.backward();opt.step()
 heads[name]=h.eval()
 torch.save(h.state_dict(),dest/(name+'.pt'))
 print(name,loss.item(),flush=True)
net=dict(models())['100%']
with torch.inference_mode(),(dest/'cases.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('source grid seed method weight joint position angle complete'.split())
 for i,(s,g,x) in enumerate(samples()):
  n=g*g
  for seed in (41017,41018,41019):
   t=np.random.default_rng(seed+int(hashlib.sha256(s.encode()).hexdigest()[:8],16)+g).integers(4,size=n)
   idx=(4*np.arange(n)[:,None]+(np.arange(4)-t[:,None])%4).ravel()
   if seed==41017:
    k,_,avg=costs(net,x,t)
    F=features(x,t)
    inv=np.argsort(idx)
    raw=avg[np.ix_(inv,inv)]
    a,b=np.where(np.isfinite(raw))
    aa,bb=torch.tensor(a,device='cuda'),torch.tensor(b,device='cuda')
    Z=F[inv[a],inv[b]]
   else:
    k=x['kinds'].ravel()[idx].reshape(n,4)
    avg=raw[np.ix_(idx,idx)]
   def test(m,d,c):
    result=solve(k,c,g,True)
    w.writerow([s,g,seed,m,d,*metrics(result,x['positions'],t,g)])
   test('base',0,avg)
   sides=torch.tensor(np.argsort(idx)%4,device='cuda')
   X=torch.cat([Z,eye[sides[aa]],eye[sides[bb]]],1)
   for name,h in heads.items():
    if name=='invariant':X[:,6:]=0
    mat=torch.zeros((4*n,4*n),device='cuda')
    mat[aa,bb]=nn.functional.softplus(-h(X).flatten())
    add=((mat+mat.T)/2).cpu().numpy()[np.ix_(idx,idx)]
    for d in ([.05,.2,.8] if seed==41017 else [.05]):
     test(name,d,avg+d*add)
  f.flush()
  if i%25==0:print('done',i,flush=True)

