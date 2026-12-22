from cross import *
import undo20,inspect
source=inspect.getsource(undo20._fill.py_func).split('def _fill',1)[1]
source='def replay'+source.replace('maxbranch):','maxbranch,events):',1).replace('done[u]=False;b[pos]=-1','events[push+pop-1]=(-1,pos,u);done[u]=False;b[pos]=-1').replace('b[pos]=u;done[u]=True','events[push+pop]=(1,pos,u);b[pos]=u;done[u]=True')
exec(source)
def main():
    nets=dict(models())
    with (root/'study/five.csv').open() as f:
        targets={(r['source'],int(r['grid']),r['model']) for r in csv.DictReader(f) if int(r['fast'])==0 and int(r['search'])==int(r['grid'])**2}
    for s,g,x in samples():
        for m,net in nets.items():
            if (s,g,m) not in targets:continue
            state=net.score_static({j:x[j] for j in ('a','b','patches','color','shape')})
            k,c,b,d=initial(dict(k=x['kinds'],a=x['a'],b=x['b'],gate=-state.scores['gate'].cpu().numpy()))
            if b is not None:continue
            a,t=undo20.undo(k,c)
            if a is None or not t['pop'] or not np.array_equal(a[tuple(x['positions'].T)],np.arange(g*g)):continue
            n=g*g
            y,z=np.divmod(np.arange(n),g)
            edge=np.stack([y==0,z==g-1,y==g-1,z==0],1)
            near=np.arange(n)[:,None]+np.array([-g,1,g,-1]);near[edge]=-1
            dom=np.all(edge[:,None,:]==(k[None,:,:]==2),axis=2)
            events=np.zeros((24*n,3),int)
            r=replay(c,near,dom,12*n,5,events)
            assert np.array_equal(r[0],a.ravel())
            rec=dict(source=s,grid=g,model=m,components=d['components'],stats=t,events=events[:t['push']+t['pop']].tolist(),board=a.tolist())
            print(s,g,m,t)
            (root/'study/trace.json').write_text(json.dumps(rec))
            return
    print('No matching case')
with torch.inference_mode():main()
