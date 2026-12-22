"""Offline frozen panel intervention, run as python -B injection.py. No model fitting."""
import os,hashlib,json,csv,collections,time,sys
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from functools import lru_cache
W=Path(__file__).resolve().parent
D=W.parents[1]/'final_1217'
S=D/'experiments/separated'
H=S/'half'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SEED=20261220;EPS=1e-6
def data(r):
    n=r['grid'];src=r['source']
    with np.load(W.parent/'half'/'obs'/f'{n}-{src}.npz',allow_pickle=False) as z:
        k=z['kt'];native=z['native']
        alt=not np.array_equal(k,z['k'])
        p='alt_' if alt else ''
        a,b=z[p+'a'].astype(int),z[p+'b'].astype(int)
        gate=np.full((4,n*n,n*n),np.inf)
        gate[a%4,a//4,b//4]=gate[b%4,b//4,a//4]=z[p+'gate']
        idx=z['pos']@np.array([n,1])
        assert np.array_equal(np.sort(idx),np.arange(n*n))
        return np.argsort(idx),k,gate,native,alt,str(z['sha'])
def legal(x,k,n):
    z=k[x].reshape(n,n,4)
    assert np.all(z[0,:,0]==2) and np.all(z[-1,:,2]==2) and np.all(z[:,0,3]==2) and np.all(z[:,-1,1]==2)
    assert np.all(z[:-1,:,2]+z[1:,:,0]==1) and np.all(z[:,:-1,1]+z[:,1:,3]==1)
def pair_list(x,k):
    # Include all pairs with identical ordered N,E,S,W tab/blank/border signature.
    code=k[x].astype(int)@np.array([27,9,3,1])
    return np.where(np.triu(code[:,None]==code[None,:],1))
def interventions(truth,k,native,seed):
    # Select swaps by independent same-side appearance, never by a solver's judgments.
    l,r=pair_list(truth,k)
    assert len(l)>0
    X=native[:,:,0,3:-3,:].astype(float).reshape(len(truth),-1)
    d=cdist(X,X,'sqeuclidean')[truth[l],truth[r]]/X.shape[1]
    rng=np.random.default_rng(seed)
    ix=int(rng.integers(len(l)))
    near=int(rng.choice(np.flatnonzero(d==d.min())))
    for kind,j in [('clean',None),('uniform',ix),('nearest',near)]:
        x=truth.copy()
        if j is not None:
            a,b=int(l[j]),int(r[j]);x[a],x[b]=x[b],x[a]
            yield kind,x,(a,b),float(np.sqrt(d[j])),len(d)
        else:yield kind,x,(-1,-1),None,len(d)
def native_cost(k,native):
    # Local equivalent of final_1217/solver17.py::native for equal-type legal replacements.
    c=np.full((4,len(k),len(k)),np.inf)
    for d in [1,2]:
        e=(d+2)%4
        for typ in [0,1]:
            l=np.flatnonzero(k[:,d]==typ);r=np.flatnonzero(k[:,e]==1-typ)
            a=native[l,d,:,3:-3,:].astype(float);b=native[r,e,:,-4:2:-1,:].astype(float)
            def dist(x,y):return cdist(x.reshape(len(x),-1),y.reshape(len(y),-1),'sqeuclidean')/x.shape[1]/3
            u=dist(a[:,0],b[:,0]);v=dist(a.mean(1),b.mean(1))
            z=dist(1.5*a[:,0]-.5*a[:,1],1.5*b[:,0]-.5*b[:,1])
            c[d][np.ix_(l,r)]=3*np.log(.4+u)+1.2*np.log(.4+v)+1.2*np.log(.4+z)
        c[e]=c[d].T
    return c
@lru_cache(None)
def coord(n):
    ids=np.arange(n*n).reshape(n,n);p=np.pad(ids,1,constant_values=-1)
    return np.stack((p[:-2,1:-1],p[1:-1,2:],p[2:,1:-1],p[1:-1,:-2]),2).reshape(-1,4)
def total(x,C):
    n=int(np.sqrt(len(x)));b=x.reshape(n,n)
    return C[1,b[:,:-1],b[:,1:]].sum()+C[2,b[:-1,:],b[1:,:]].sum()
def gains(x,left,right,C):
    # Global energy reduction; each shared seam counts once. Per-side controls use only a single common direction.
    nb=coord(int(np.sqrt(len(x))))
    sides=np.arange(4)[None,:]
    def center(i,j):
        a=nb[i]
        touch=a==j[:,None]
        post=np.where(touch,x[i,None],x[a])
        curr=C[sides,x[i,None],x[a]]
        proposed=C[sides,x[j,None],post]
        with np.errstate(invalid='ignore'):
            diff=np.where(a>=0,curr-proposed,0)
        assert np.isfinite(diff).all()
        return diff,touch
    L,t1=center(left,right);R,t2=center(right,left)
    single=L+R
    all4=single.sum(1)-(R*t2).sum(1)
    return single,all4
def decide(x,k,G,N):
    # Only the current board, edge types and seam-cost tables enter this function.
    l,r=pair_list(x,k)
    one,g=gains(x,l,r,G);_,native=gains(x,l,r,N)
    def best(v):
        order=np.argpartition(v,-2)[-2:]
        i=order[np.argmax(v[order])]
        a,b=sorted(v[order])
        gap=float(b-max(0.,a))
        choice=(int(l[i]),int(r[i])) if gap>EPS else (-1,-1)
        return choice,float(b),gap
    out={name:best(one[:,i]) for i,name in enumerate(['north','east','south','west'])}
    out.update(gate4=best(g),native4=best(native))
    ok=out['gate4'][0]==out['native4'][0]
    out['agree4']=out['gate4'] if ok else ((-1,-1),None,None)
    return out
def simulate():
    panel=read(D/'split.json')['panel'];used={r['source'] for r in read(S/'train.json')[:44992]}
    assert len(panel)==200 and len({r['source'] for r in panel})==100
    assert not used.intersection({r['source'] for r in panel})
    assert sha(H/'model.pt')==read(H/'snapshot.json')['model']
    assert sha(S/'train.json')==read(S/'verified.json')['train']
    records=[]
    start=time.perf_counter()
    for idx,r in enumerate(panel):
        truth,k,G,t,alt,h=data(r)
        grid=r['grid'];s=r['source'];seed=SEED+int(h[:12],16)
        legal(truth,k,grid)
        N=native_cost(k,t)
        for kind,x,gt,rmse,count in interventions(truth,k,t,seed):
            legal(x,k,grid)
            options=decide(x,k,G,N)
            for method,(pick,v,gap) in options.items():
                pred=x.copy()
                moved=pick[0]>=0
                if moved:
                    i,j=pick;pred[i],pred[j]=pred[j],pred[i]
                    if method in ('gate4','native4'):
                        C=G if method=='gate4' else N
                        assert abs((total(x,C)-total(pred,C))-v)<1e-5
                legal(pred,k,grid)
                hits=int(np.sum(pred==truth))
                assert (pick==gt)==(hits==grid**2)
                records.append(dict(source=s,grid=grid,layout_hash=h,relocalized=int(alt),group=kind,method=method,
                    candidate_count=count,swap_rmse=rmse,injected_a=gt[0],injected_b=gt[1],selected_a=pick[0],selected_b=pick[1],
                    best_gain=v,margin=gap,changed=int(moved),wrong_edit=int(moved and hits<grid**2),exact=int(hits==grid**2),hits=hits))
        if idx%25==24:print(idx+1,round(time.perf_counter()-start,1),flush=True)
    with (W/'trials.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
    (W/'provenance.json').write_text(json.dumps(dict(panel=sha(D/'split.json'),model=sha(H/'model.pt'),seed=SEED,eps=EPS,script=sha(Path(__file__)),numpy=np.__version__),indent=2))
if __name__=='__main__':simulate()

