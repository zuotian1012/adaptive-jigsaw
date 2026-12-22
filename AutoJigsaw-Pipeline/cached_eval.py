import sys, csv, json, time
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'reasoning_1220'))
from solve20 import initial,refine,augment,legal,SRC
from common17 import JigsawNetwork,torch
import numpy as np
torch.set_num_threads(1)
old=next(root.parent.glob('*/AutoJigsaw-mini/runs/replay546')).parents[1]
read=lambda p:json.loads(p.read_bytes())
spec=read(old/'data/full_validation750.json')
allowed={(x['source'],x['grid']) for x in read(old/'data/full_validation_unseen546.json')}
train={x['source'] for x in read(SRC/'train.json')}
device='cuda' if torch.cuda.is_available() else 'cpu'
nets={}
five='--five' in sys.argv
paths=[('half',SRC/'half/model.pt'),('pilot',old/'weights/pilot_step_768.pt'),('chosen',old/'weights/chosen.pt')]
if five:
    import hashlib
    folder=root/'weights/separated'
    paths=[]
    for name,v in read(folder/'manifest.json').items():
        p=folder/v['checkpoint']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==v['checkpoint_sha256']
        paths.append((name,p))
for name,p in paths:
    net=JigsawNetwork()
    net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['network_state'])
    nets[name]=net.eval().to(device)
print(device,list(nets),flush=True)
dest=root/('study/five.csv' if five else 'study/cached.csv')
done=set()
if dest.exists():
    with dest.open() as f: done={(r['model'],r['source'],int(r['grid'])) for r in csv.DictReader(f)}
with dest.open('a',newline='') as f, torch.inference_mode():
    w=csv.writer(f)
    if not f.tell():w.writerow('model source grid fast search trigger search_ms'.split())
    for i,p in enumerate(sorted((old/'runs/replay546/cache').glob('*.npz'))):
        r=spec[int(p.stem)]
        s,g=r['source'],r['grid']
        assert (s,g) in allowed and s not in train
        with np.load(p) as data:x=dict(data)
        assert len(x['positions'])==g*g
        for name,net in nets.items():
            if (name,s,g) in done:continue
            state=net.score_static({a:x[a] for a in ('a','b','patches','color','shape')})
            z=dict(k=x['kinds'],a=x['a'],b=x['b'],gate=-state.scores['gate'].cpu().numpy())
            k,c,b,d=initial(z)
            t=time.perf_counter()
            a=augment(k,c,refine(k,c,b,{},'gate'),{},'gate') if d['trigger'] else b
            ms=(time.perf_counter()-t)*1000
            def hits(board):
                if board is None:return 0
                assert legal(board,k)
                return int((board[tuple(x['positions'].T)]==np.arange(g*g)).sum())
            w.writerow([name,s,g,hits(b),hits(a),int(d['trigger']),round(ms,3)])
            f.flush()
        if i%100==0:print(i,flush=True)
