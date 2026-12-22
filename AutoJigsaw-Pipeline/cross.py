import sys,csv,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'reasoning_1220'))
from solve20 import initial,refine,augment,legal,SRC,asm,reason,native
from common17 import JigsawNetwork,torch
from autojigsaw.assembly import add_swap_candidates,rerank,_as_board
import numpy as np
torch.set_num_threads(1)
old=next(root.parent.glob('*/AutoJigsaw-mini/runs/replay546')).parents[1]
read=lambda p:json.loads(p.read_bytes())
spec=read(old/'data/full_validation750.json')
folder=root/'weights/separated'
def models():
    for name,v in read(folder/'manifest.json').items():
        p=folder/v['checkpoint']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==v['checkpoint_sha256']
        net=JigsawNetwork()
        net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['network_state'])
        yield name,net.eval().cuda()
def samples():
    for p in sorted((old/'runs/replay546/cache').glob('*.npz')):
        r=spec[int(p.stem)]
        with np.load(p) as d:x=dict(d)
        yield r['source'],r['grid'],x
def run():
    nets=dict(models())
    route=torch.load(root/'reference/half/benefit.pt',weights_only=True,map_location='cpu')
    router=torch.nn.Sequential(torch.nn.Linear(18,24),torch.nn.ReLU(),torch.nn.Linear(24,4))
    router.load_state_dict(route['state'])
    dest=root/'study/cross.csv'
    done=set()
    if dest.exists():
        with dest.open() as f:done={(r['model'],r['source'],int(r['grid'])) for r in csv.DictReader(f)}
    with dest.open('a',newline='') as f,torch.inference_mode():
        w=csv.writer(f)
        if not f.tell():w.writerow('model source grid fast search strip strip_search trigger valid conflicts risk benefit color cnn fixed sum mlp transformer'.split())
        for i,(s,g,x) in enumerate(samples()):
            k=x['kinds']
            pc=reason.relative_costs(native(dict(kt=k,native=x['strips'][:,:,:3]*255)))
            def hit(b):
                if b is None or not legal(b,k):return 0
                return int((b[tuple(x['positions'].T)]==np.arange(g*g)).sum())
            for m,net in nets.items():
                if (m,s,g) in done:continue
                st=net.score_static({j:x[j] for j in ('a','b','patches','color','shape')})
                z=dict(k=k,a=x['a'],b=x['b'],gate=-st.scores['gate'].cpu().numpy())
                _,c,b,d=initial(z)
                a=h=l=b
                if d['trigger']:
                    a=augment(k,c,refine(k,c,b,{},'gate'),{},'gate')
                    mc=pc+.4*c
                    h=asm(k,mc)[0]
                    l=augment(k,mc,refine(k,mc,h,{},'mix'),{},'mix')
                pr=(router((torch.tensor(d['x'])-route['mu'])/route['sd'])-route['pos'].log()).sigmoid()
                extra=['']*6
                if m=='100%':
                    extra=[]
                    for cost in (st.costs[:,0],st.costs[:,2],-st.scores['fixed']):
                        _,cc,bb,_=initial(dict(z,gate=cost.cpu().numpy()))
                        extra.append(hit(bb))
                    proposals=add_swap_candidates([('base',bb)],cc,k,12) if bb is not None else []
                    for mode in ('sum','mlp','transformer'):
                        pred=rerank(net,st,proposals,mode=mode)
                        extra.append(hit(_as_board(pred['pieces'],g)) if pred else hit(bb))
                w.writerow([m,s,g,hit(b),hit(a),hit(h),hit(l),int(d['trigger']),int(b is not None),d['conflicts'],float(pr[0]),float(pr[1]),*extra])
                f.flush()
            if i%50==0:print(i,flush=True)
if __name__=='__main__':run()
