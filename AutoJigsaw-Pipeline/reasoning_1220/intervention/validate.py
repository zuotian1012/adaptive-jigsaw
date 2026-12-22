"""Independent recomputation of swap scores, no downloads."""
from injection import *
def brute(x,k,c):
    n=int(np.sqrt(len(x))); board=x.reshape(n,n);idx=np.arange(n*n)
    left,right=pair_list(x,k)
    # Build all substitutions into a fixed surrounding board with broadcast indexing.
    gain=np.zeros(len(left))
    sidegain=[]
    for d in range(4):
        nb=coord(n)[:,d]
        # directed costs for each single orientation, explicitly recalculating two affected origins
        z=np.zeros(len(left))
        for start,end in [(left,right),(right,left)]:
            active=nb[start]>=0
            i,j=start[active],end[active]
            old=x[nb[i]]
            new=old.copy()
            shared=nb[i]==j
            new[shared]=x[i[shared]]
            z[active]+=c[d,x[i],old]-c[d,x[j],new]
            w=np.ones(len(i));w[shared]=.5
            gain[active]+=w*(c[d,x[i],old]-c[d,x[j],new])
        sidegain.append(z)
    gs=gains(x,left,right,c)
    assert np.allclose(gs[0],np.stack(sidegain,axis=1))
    assert np.allclose(gs[1],gain)
    # Compare against full-board energy from scratch on every legal pair on an audit subset
    baseline=total(x,c)
    for a,b,g in zip(left,right,gain):
        cp=x.copy();cp[a],cp[b]=cp[b],cp[a]
        assert abs(baseline-total(cp,c)-g)<1e-5
    return len(left)
q=read(D/'split.json')['panel']
raw=list(csv.DictReader((W/'trials.csv').open(encoding='utf-8-sig')))
assert len(raw)==4200
ridx={(r['source'],int(r['grid']),r['group'],r['method']):r for r in raw}
assert len(ridx)==len(raw)
total_swaps=0
for r in q[:6]:
    b,k,G,pix,alt,h=data(r);N=native_cost(k,pix)
    for group,x,injected,rmse,n in interventions(b,k,pix,SEED+int(h[:12],16)):
        for C in (G,N):total_swaps+=brute(x,k,C)
        for m,(pair,_,_) in decide(x,k,G,N).items():
            row=ridx[r['source'],r['grid'],group,m]
            assert pair==(int(row["selected_a"]),int(row["selected_b"]))
print(total_swaps,'swaps validated via entire board energies')
print('Clean errors by method',collections.Counter(r['method'] for r in raw if r['group']=='clean' and r['changed']=='1'))
print('Uniform-nearest collisions',sum(1 for r in q if all(ridx[r['source'],r['grid'],'uniform','gate4'][key]==ridx[r['source'],r['grid'],'nearest','gate4'][key] for key in ['injected_a','injected_b'])))
print('Nearest without source and minimum rmse',[(r['source'],r['grid'],r['swap_rmse']) for r in raw if r['group']=='nearest' and r['method']=='agree4' and r['exact']=='0'])
print('Alternate extraction',sum(int(r['relocalized']) for r in raw if r['method']=='agree4' and r['group']=='clean'))

