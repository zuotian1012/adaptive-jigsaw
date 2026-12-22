"""Frozen edge encoder, blind orientation search, global quarter-turn invariant scoring."""
from cross import *
def costs(net,x,turn):
    n=len(turn)
    idx=(np.arange(4)[None,:]-turn[:,None])%4+4*np.arange(n)[:,None]
    # Restore clockwise tangent before shuffling the four sides of each piece.
    patch=x['patches'].copy()
    flip=np.isin(np.arange(n*4)%4,[0,3])
    patch[flip]=patch[flip,...,::-1]
    patch=torch.tensor(patch[idx.ravel()],device='cuda').float()/255
    k=x['kinds'].ravel()[idx]
    u,v=np.where((k.ravel()[:,None]+k.ravel()[None,:]==1)&(np.arange(4*n)[:,None]//4!=np.arange(4*n)[None,:]//4))
    rgb=torch.tensor(x['strips'].reshape(n*4,4,64,3)[idx.ravel(),0,3:-3],device='cuda').float()
    color=torch.cdist(rgb.flatten(1),rgb.flip(1).flatten(1),p=1)/rgb[0].numel()
    color=torch.log1p(color/.001)/5
    h,hf=[torch.cat([net.encoder(a) for a in z.split(128)]) for z in (patch,patch.flip(-1))]
    u,v=torch.tensor(u,device='cuda'),torch.tensor(v,device='cuda')
    def score(f,g):
        deep=torch.cat([torch.nn.functional.softplus(net.pair(torch.cat([(f[a]-g[b]).abs(),f[a]*g[b]],1)).flatten()) for a,b in zip(u.split(8192),v.split(8192))])
        mat=torch.full_like(color,torch.inf)
        mat[u,v]=net.logits.softmax(0)[[0,2]]@torch.stack([color[u,v],deep])
        return mat
    a=score(h,hf)
    return k,a.cpu().numpy(),((a+a.T)/2).cpu().numpy()

def solve(k,c,g,rot,width=32):
    n=g*g
    choices=np.arange(4*n) if rot else np.arange(0,4*n,4)
    edges=(np.arange(4)-choices[:,None]%4)%4+4*(choices[:,None]//4)
    flat=k.ravel()[edges]==2
    hist=np.empty((1,n),int)
    used=np.zeros((1,n),bool)
    val=np.zeros(1)
    for i in range(n):
        r,j=divmod(i,g)
        ids=np.flatnonzero((flat==[r==0,j==g-1,r==g-1,j==0]).all(1))
        if not len(ids):return None
        scores=np.broadcast_to(val[:,None],(len(val),len(ids))).copy()
        if r:scores+=c[edges[hist[:,i-g],2,None],edges[ids,0]]
        if j:scores+=c[edges[hist[:,i-1],1,None],edges[ids,3]]
        scores[used[:,choices[ids]//4]]=np.inf
        a=np.flatnonzero(np.isfinite(scores))
        if not len(a):return None
        win=a[np.argsort(scores.ravel()[a],kind='stable')[:width]]
        val=scores.ravel()[win]
        parent,sel=np.unravel_index(win,scores.shape)
        hist=hist[parent];used=used[parent]
        hist[:,i]=ids[sel]
        used[np.arange(len(win)),choices[ids[sel]]//4]=True
    return choices[hist[0]].reshape(g,g)
def metrics(b,pos,t,g):
    if b is None:return 0,0,0,0
    gt=np.empty((g,g),int);gt[tuple(pos.T)]=np.arange(g*g)
    vals=[]
    for q in range(4):
        ok=b//4==np.rot90(gt,-q)
        angle=(t[b//4]+b%4)%4==q
        vals.append((int((ok&angle).sum()),int(ok.sum()),int(angle.sum()),1))
    return max(vals)
if __name__=='__main__':
    net=dict(models())['100%']
    with torch.inference_mode(),(root/'study/rotation.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('source grid mode joint position angle complete'.split())
        for i,(s,g,x) in enumerate(samples()):
            turn=np.random.default_rng(41017+int(hashlib.sha256(s.encode()).hexdigest()[:8],16)+g).integers(4,size=g*g)
            k,c,avg=costs(net,x,turn)
            inv=((np.arange(4)+turn[:,None])%4+4*np.arange(g*g)[:,None]).ravel()
            assert np.array_equal(k.ravel()[inv],x['kinds'].ravel())
            for m in ['upright','blind','search','aug']:
                if m=='upright':
                    b=solve(x['kinds'],avg[np.ix_(inv,inv)],g,False)
                else:b=solve(k,c if m=='search' else avg,g,m!='blind')
                w.writerow([s,g,m,*metrics(b,x['positions'],turn if m!='upright' else turn*0,g)])
            f.flush()
            if i%100==0:print(i,flush=True)
