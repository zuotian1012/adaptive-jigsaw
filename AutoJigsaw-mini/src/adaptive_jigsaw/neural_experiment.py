"""Round-four frozen splits, bounded collection and small learned seam scorer."""
import argparse,os,sys,time,random,shutil,traceback
from pathlib import Path
import numpy as np
from adaptive_jigsaw.common import read_json,write_json,file_hash,sample_key
from adaptive_jigsaw.config import ROOT
from adaptive_jigsaw.data.download import HubClient
from adaptive_jigsaw.data.jigshape import load_ground_truth
from adaptive_jigsaw.features.seam import extract,candidate_features,labels,cost_tensor,VERSION
from adaptive_jigsaw.evaluation.metrics import evaluate

def freeze(out):
    if (out/'manifest.json').exists():return read_json(out/'manifest.json')
    index=read_json(ROOT/'work/round2/split_index.json')['splits'];excluded=set()
    for path in out.parent.glob('*/manifest.json'):
        for s in read_json(path).get('samples',[]):excluded.add(s['puzzle_id'])
    for s in read_json(out.parent/'summary.json')['samples']:excluded.add(s['puzzle_id'])
    excluded.update(read_json(out.parent/'experiments/ablation.json')['heldout_ids'])
    rng=random.Random(20261120);train=sorted(set(index['train'])-excluded);valid=sorted(set(index['validation'])-excluded);rng.shuffle(train);rng.shuffle(valid)
    samples=[]
    for role,ids,split,grids in [('train',train[:64],'train',[8]),('tune',valid[:12],'validation',[4,8,12]),('test',valid[12:36],'validation',[4,8,12,16])]:
        for j,ident in enumerate(ids):samples.append(dict(role=role,puzzle_id=ident,split=split,grid_size=grids[j%len(grids)]))
    m=dict(seed=20261120,revision='636aee0513ce75488f455555d1ad8f595c5c5044',repo_id='ShawnLi02/JigShape-Train',samples=samples,feature_version=VERSION,
           selection='Train on train only. Tune model/solver on tune only. Freeze before accessing test metrics. Failures count zero.',network='48-64-32-1 listwise matching network',seeds=[42,43,44],excluded_ids=sorted(excluded))
    write_json(out/'manifest.json',m);return m

def collect(out,start,count=4):
    m=freeze(out);client=HubClient(m['repo_id'],retries=2,timeout=60)
    for i,s in enumerate(m['samples'][start:start+min(count,4)],start):
        name=f"{i:03d}_{s['role']}_{s['grid_size']}";dest=out/'samples'/name;dest.mkdir(parents=True,exist_ok=True)
        if (dest/'sample.json').exists():continue
        scratch=out/'downloads'/name;scratch.mkdir(parents=True,exist_ok=True);t=time.perf_counter();r=dict(name=name,sample=s,status='running')
        try:
            for f in ['layout.png','ground_truth.json']:client.download(m['revision'],sample_key(s)+'/'+f,scratch/f)
            r['download_seconds']=time.perf_counter()-t;r['input_sha256']=file_hash(scratch/'layout.png')
            data=extract(scratch/'layout.png',s['grid_size']);x,identities=candidate_features(data)
            truth=load_ground_truth(scratch/'ground_truth.json',s['grid_size']);y=labels(identities,truth)
            np.savez_compressed(dest/'features.npz',**data,x=x,identities=identities,y=y)
            r.update(status='ok',targets=truth,extraction_seconds=float(data['extraction_seconds']),feature_seconds=time.perf_counter()-t-r['download_seconds'],candidate_recall=float(y.sum()/(2*s['grid_size']*(s['grid_size']-1))),pairs=len(y))
        except Exception:r.update(status='failed',error=traceback.format_exc())
        finally:
            r['total_seconds']=time.perf_counter()-t;write_json(dest/'sample.json',r)
            target=scratch.resolve();assert target.is_relative_to(out.resolve()) and target.name==name;shutil.rmtree(target)
        print(name,s['puzzle_id'],r['status'],r.get('candidate_recall'),round(r['total_seconds'],2),flush=True)

def items(out,role):
    return [(read_json(p),dict(np.load(p.parent/'features.npz')) if (p.parent/'features.npz').exists() else None) for p in sorted((out/'samples').glob('*/sample.json')) if read_json(p)['sample']['role']==role]

def groups(d,include_singletons=False):
    ident=d['identities'];out=[]
    for a,b in [(0,1),(2,3)]:
        keys=ident[:,a]*4+ident[:,b]
        for key in np.unique(keys):
            ii=np.flatnonzero(keys==key)
            if d['y'][ii].any() and (include_singletons or len(ii)>1):out.append((ii,int(d['y'][ii].argmax())))
    return out

def predict(x,ck):
    z=(x-np.array(ck['mean']))/np.array(ck['std'])
    for j,l in enumerate(ck['layers']):
        z=z@np.array(l['weight']).T+np.array(l['bias'])
        if j<len(ck['layers'])-1:z=np.maximum(z,0)
    return z[:,0]

def local(items,ck=None,kind='color'):
    values=[]
    for r,d in items:
        if d is None:values.append(0.);continue
        scores=-predict(d['x'],ck) if ck else baseline(d['x'],kind)
        count=sum(bool(d['y'][ii[np.argmin(scores[ii])]]) for ii,_ in groups(d,include_singletons=True))
        g=r['sample']['grid_size'];values.append(count/(4*g*(g-1)))
    return float(np.mean(values))

def baseline(x,kind):
    if kind=='color':return x[:,:3].mean(1)
    if kind=='deep_color':return x[:,18:21].mean(1)
    if kind=='gradient':return x[:,36:39].mean(1)+.5*x[:,39:42].mean(1)
    return .5*x[:,:3].mean(1)+.5*x[:,36:39].mean(1)

def train(out,steps=2400):
    import torch
    from torch import nn
    torch.set_num_threads(4);torch.set_num_interop_threads(2)
    tr=items(out,'train');va=items(out,'tune');usable=[(r,d) for r,d in tr if d is not None]
    xx=np.concatenate([d['x'] for _,d in usable]);mean=xx.mean(0);std=np.maximum(xx.std(0),.005)
    gx=[];gc=[];puzzles=[]
    for r,d in usable:
        own=[]
        for ii,y in groups(d):own.append(len(gx));gx.append((d['x'][ii]-mean)/std);gc.append(y)
        puzzles.append(own)
    size=max(map(len,gx));x=np.zeros((len(gx),size,xx.shape[1]),np.float32);mask=np.zeros((len(gx),size),bool)
    for i,v in enumerate(gx):x[i,:len(v)]=v;mask[i,:len(v)]=True
    device='cuda' if torch.cuda.is_available() else 'cpu';x=torch.tensor(x,device=device);mask=torch.tensor(mask,device=device);target=torch.tensor(gc,device=device)
    modeldir=ROOT/'checkpoints'/read_json(out/'manifest.json').get('checkpoint_namespace','round4');modeldir.mkdir(exist_ok=True)
    report=dict(train_sources=len(usable),queries=len(gx),device=device,baselines={k:local(va,kind=k) for k in ['color','deep_color','gradient','fusion']},models=[])
    for seed in [42,43,44]:
        torch.manual_seed(seed);rng=np.random.default_rng(seed);model=nn.Sequential(nn.Linear(xx.shape[1],64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1)).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001);best=-1;history=[];t=time.perf_counter()
        for step in range(steps):
            chosen=[rng.choice(puzzles[rng.integers(len(puzzles))]) for _ in range(64)];ii=torch.tensor(chosen,device=device)
            logits=model(x[ii]).squeeze(-1).masked_fill(~mask[ii],-1e9);loss=nn.functional.cross_entropy(logits,target[ii]);opt.zero_grad();loss.backward();opt.step()
            if step%200==0 or step==steps-1:
                ck=dict(mean=mean.tolist(),std=std.tolist(),layers=[dict(weight=l.weight.detach().cpu().tolist(),bias=l.bias.detach().cpu().tolist()) for l in model if isinstance(l,nn.Linear)],seed=seed,step=step,feature_version=read_json(out/'manifest.json')['feature_version'],source_ids=[r['sample']['puzzle_id'] for r,d in usable],parameter_count=sum(p.numel() for p in model.parameters()))
                score=local(va,ck);history.append(dict(step=step,loss=float(loss.item()),tune_top1=score))
                if score>best:best=score;chosen_ck=ck
                print('TRAIN',seed,step,round(loss.item(),4),round(score,4),flush=True)
        chosen_ck.update(history=history,training_seconds=time.perf_counter()-t,selection='maximum tuning macro Top1; earliest tie',device=device)
        write_json(modeldir/f'seam_{seed}.json',chosen_ck);report['models'].append(dict(seed=seed,tune_top1=best,selected_step=chosen_ck['step'],seconds=chosen_ck['training_seconds']))
        write_json(out/'training.json',report)
    return report

def assess(out,role='tune',variants=None):
    from adaptive_jigsaw.solvers.table_zolver import solve
    path=out/f'whole_{role}.json';report=read_json(path) if path.exists() else dict(records=[],summaries={})
    variants=variants or ['color','gradient','fusion','neural42','neural43','neural44']
    for tag in variants:
        namespace=read_json(out/'manifest.json').get('checkpoint_namespace','round4')
        ck=read_json(ROOT/f'checkpoints/{namespace}/seam_{tag[-2:]}.json') if tag.startswith('neural') else None
        for r,d in items(out,role):
            if any(v['name']==r['name'] and v['variant']==tag for v in report['records']):continue
            if d is None:res=dict(status='failed',pieces=[],error=r.get('error'),solve_seconds=0)
            else:
                t=time.perf_counter();v=np.logaddexp(0,-predict(d['x'],ck)) if ck else baseline(d['x'],tag)
                c=cost_tensor(d['identities'],v,len(d['kinds']));scoring=time.perf_counter()-t;res=solve(d,c);res['scoring_seconds']=scoring
            truth=r.get('targets');m=evaluate(res['pieces'],truth,execution_ok=res['status']=='ok') if truth else dict(pa=0,aa=0,position_em=0,em=0,valid_layout=False)
            row=dict(name=r['name'],variant=tag,sample=r['sample'],result=res,metrics=m);report['records'].append(row);write_json(path,report)
            print(role,tag,r['name'],'PA',round(m['pa'],4),'EM',m['position_em'],'solve',round(res['solve_seconds'],3),flush=True)
        rows=[v for v in report['records'] if v['variant']==tag];report['summaries'][tag]={k:float(np.mean([v['metrics'][k] for v in rows])) for k in ['pa','aa','position_em','em','valid_layout']};write_json(path,report)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage');p.add_argument('--out',type=Path,required=True);p.add_argument('--start',type=int,default=0);p.add_argument('--count',type=int,default=4);p.add_argument('--role',default='tune');p.add_argument('--variants',nargs='+');a=p.parse_args();a.out.mkdir(exist_ok=True)
    cache=ROOT/'work/round4';cache.mkdir(exist_ok=True)
    for key in ['NUMBA_CACHE_DIR','MPLCONFIGDIR','TEMP','TMP','ZOLVER_TEMP_DIR']:
        target=cache/key;target.mkdir(exist_ok=True);os.environ[key]=str(target)
    if a.stage=='freeze':freeze(a.out)
    elif a.stage=='collect':collect(a.out,a.start,a.count)
    elif a.stage=='train':train(a.out)
    elif a.stage=='assess':assess(a.out,a.role,a.variants)



