"""Bounded, source-disjoint follow-up experiment; one downloaded batch at a time."""
from __future__ import annotations
import argparse
import copy
import os
from pathlib import Path
import random
import shutil
import time
import traceback
import numpy as np
from adaptive_jigsaw.common import read_json, write_json, file_hash, sample_key
from adaptive_jigsaw.config import ROOT, load_config
from adaptive_jigsaw.data.download import HubClient
from adaptive_jigsaw.data.prepare import prepare_sample
from adaptive_jigsaw.data.jigshape import load_ground_truth
from adaptive_jigsaw.models.weight_net import labeled_pairs
from adaptive_jigsaw.pipeline import native_subprocess, environment_info
from adaptive_jigsaw.evaluation.metrics import evaluate
from adaptive_jigsaw.matching.adaptive import predict_weights
from adaptive_jigsaw.models.query_gate import query_rows


def remove_owned(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    if path != root and path.is_relative_to(root) and path.exists():
        shutil.rmtree(path)


def freeze(out):
    path = out/'manifest.json'
    if path.exists(): return read_json(path)
    config = load_config('configs/baseline.yaml', random_rotation=False)
    index = read_json(ROOT/'work/round2/split_index.json')['splits']
    old = read_json(out.parent/'summary.json')
    excluded = {r['puzzle_id'] for r in old['samples']}
    previous = read_json(out.parent/'experiments/ablation.json')
    excluded.update(previous['heldout_ids'])
    rng = random.Random(20261102)
    train = sorted(set(index['train'])-excluded); rng.shuffle(train)
    valid = sorted(set(index['validation'])-excluded); rng.shuffle(valid)
    samples=[]
    for role, ids, split in [('train',train[:24],'train'),('tune',valid[:6],'validation'),('test',valid[6:14],'validation')]:
        for i, ident in enumerate(ids):
            samples.append(dict(role=role,puzzle_id=ident,split=split,grid_size=4 if i%2==0 else 8))
    manifest=dict(seed=20261102,revision=config['data']['revision'],repo_id=config['data']['repo_id'],
                  task='known upright; no input rotation; native frontend',samples=samples,
                  planned_alpha_grid=[round(i/20,2) for i in range(21)],
                  test_rule='No test candidate metrics before model and fixed-alpha selection are frozen')
    write_json(path,manifest)
    return manifest


def collect(out, batch_index, batch_size):
    manifest=freeze(out)
    config=load_config('configs/baseline.yaml',random_rotation=False)
    client=HubClient(manifest['repo_id'],retries=2,timeout=45)
    cache=out/'cache'; cache.mkdir(exist_ok=True)
    batch=manifest['samples'][batch_index*batch_size:(batch_index+1)*batch_size]
    for number,sample in enumerate(batch,start=batch_index*batch_size):
        name=f"{number:03d}_{sample['role']}_{sample['grid_size']}"
        dest=out/'samples'/name; dest.mkdir(parents=True,exist_ok=True)
        if (dest/'sample.json').exists():
            print('EXISTS',name,flush=True);continue
        scratch=out/'_batch'/name; scratch.mkdir(parents=True,exist_ok=True)
        record=dict(sample=sample,name=name,status='running',input_hashes={})
        started=time.perf_counter()
        try:
            for filename in ['layout.png','ground_truth.json']:
                client.download(manifest['revision'],sample_key(sample)+'/'+filename,scratch/filename)
                record['input_hashes'][filename]=file_hash(scratch/filename)
            record['download_seconds']=time.perf_counter()-started
            truth=load_ground_truth(scratch/'ground_truth.json',sample['grid_size'])
            record['targets']=truth
            prepare_sample(scratch/'layout.png',dest/'prepared',sample['grid_size'],config['preprocessing'],manifest['seed'])
            options=config['solver']
            options.update(score_mode='fast',known_upright=True,capture_pairs=True,capture_all_pairs=True,
                           extract_only=True,extraction_workers=4,timeout_seconds=180,
                           piece_cache=str(dest/'pieces.pkl'))
            options.update(frontend=manifest.get('frontend','native'),keep_luminance=manifest.get('keep_luminance',False),
                           cost_version=manifest.get('cost_version','native-ab-v1'),shape_audit=manifest.get('shape_audit',False))
            result=native_subprocess(config,dest/'prepared',scratch/'worker',cache)
            record.update(status=result['status'],timing_seconds=result.get('timing_seconds'),backend=result.get('backend'))
            raw_pairs=scratch/'worker/runtime/pairs.npz'
            if result['status']=='ok' and raw_pairs.exists():
                pairs=labeled_pairs(raw_pairs,truth,number)
                raw=dict(np.load(raw_pairs))
                np.savez_compressed(dest/'pairs.npz',**pairs)
                np.savez_compressed(dest/'edge_pairs.npz',**raw)
                geometry=scratch/'worker/runtime/geometry.npz'
                if geometry.exists():shutil.copyfile(geometry,dest/'geometry.npz')
                expected=4*sample['grid_size']*(sample['grid_size']-1)
                covered=sum(bool(pairs['y'][pairs['group']==g].any()) for g in np.unique(pairs['group']))
                record.update(rows=len(pairs['y']),positive_queries=covered,expected_internal_queries=expected,
                              candidate_recall=covered/expected)
            else:
                record['error']=result.get('error','No candidate file')
        except Exception:
            record.update(status='collection_failed',error=traceback.format_exc())
        record['total_seconds']=time.perf_counter()-started
        write_json(dest/'sample.json',record)
        if sample['role']=='train' or record['status']!='ok':
            remove_owned(dest/'prepared',out)
            (dest/'pieces.pkl').unlink(missing_ok=True)
        remove_owned(scratch,out)
        print(name,sample['puzzle_id'],record['status'],'queries',record.get('positive_queries'),
              'recall',record.get('candidate_recall'),'seconds',round(record['total_seconds'],1),flush=True)
    print('BATCH_COMPLETE',batch_index,'download cache removed',flush=True)


def dataset(out,role):
    result=[]
    for path in sorted((out/'samples').glob('*/sample.json')):
        record=read_json(path)
        if record['sample']['role']!=role: continue
        item=dict(record=record,path=path.parent,data=None)
        if record['status']=='ok' and (path.parent/'pairs.npz').exists():
            data=dict(np.load(path.parent/'pairs.npz'))
            data['query_x']=query_rows(data)
            item['data']=data
        result.append(item)
    return result


def local_metrics(items,alpha=None,checkpoint=None,legacy=False):
    per_sample=[];weight_values=[]
    for item in items:
        record=item['record']; grid=record['sample']['grid_size']; expected=4*grid*(grid-1)
        data=item['data'];correct=covered=0
        if data is not None:
            if legacy: scores=data['legacy']
            else:
                if checkpoint is None: weights=np.full(len(data['costs']),alpha)
                else:
                    x=data['query_x'] if checkpoint['feature_version']=='lab-shape-query-v1' else data['x']
                    weights=predict_weights(x,checkpoint)[:,0];weight_values.extend(weights.tolist())
                scores=weights*data['costs'][:,0]+(1-weights)*data['costs'][:,1]
            for group in np.unique(data['group']):
                ids=np.flatnonzero(data['group']==group)
                if not data['y'][ids].any(): continue
                covered+=1; correct+=int(data['y'][ids[np.argmin(scores[ids])]])
        per_sample.append(dict(name=record['name'],grid=grid,top1=correct/expected,
                               conditional_top1=correct/max(covered,1),candidate_recall=covered/expected))
    return dict(macro_top1=float(np.mean([s['top1'] for s in per_sample])) if per_sample else 0.,
                candidate_recall=float(np.mean([s['candidate_recall'] for s in per_sample])) if per_sample else 0.,
                mean_alpha=float(np.mean(weight_values)) if weight_values else alpha,
                std_alpha=float(np.std(weight_values)) if weight_values else 0.,per_sample=per_sample)


def oracle_metrics(items):
    per=[]
    for item in items:
        data=item['data'];g=item['record']['sample']['grid_size'];correct=0
        if data is not None:
            for group in np.unique(data['group']):
                ids=np.flatnonzero(data['group']==group)
                if not data['y'][ids].any(): continue
                correct+=any(data['y'][ids[np.argmin(a*data['costs'][ids,0]+(1-a)*data['costs'][ids,1])]]
                             for a in np.linspace(0,1,101))
        per.append(correct/(4*g*(g-1)))
    return float(np.mean(per))


def validation_nll(items,checkpoint):
    means=[]
    for item in items:
        d=item['data']
        if d is None:continue
        x=d['query_x'] if checkpoint['feature_version']=='lab-shape-query-v1' else d['x']
        w=predict_weights(x,checkpoint)
        logits=-(w*d['costs']).sum(-1)/.05;loss=[]
        for group in np.unique(d['group']):
            ids=np.flatnonzero(d['group']==group)
            if not d['y'][ids].any():continue
            values=logits[ids];peak=values.max();target=int(d['y'][ids].argmax())
            loss.append(float(-values[target]+peak+np.log(np.exp(values-peak).sum())))
        if loss:means.append(float(np.mean(loss)))
    return float(np.mean(means))


def fit_one(train,tune,kind,seed,checkpoint_path,steps=1200,cost_version='native-ab-v1'):
    import torch
    from torch import nn
    torch.set_num_threads(4);torch.manual_seed(seed)
    rng=np.random.default_rng(seed);device='cuda' if torch.cuda.is_available() else 'cpu'
    dim=12 if kind=='query' else 8
    feature='query_x' if kind=='query' else 'x'
    usable=[s for s in train if s['data'] is not None]
    all_x=np.concatenate([s['data'][feature] for s in usable]);mean=all_x.mean(0);std=np.maximum(all_x.std(0),1e-3)
    model=nn.Sequential(nn.Linear(dim,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,2)).to(device)
    groups=[];puzzles=[]
    for puzzle,item in enumerate(usable):
        d=item['data']; own=[]
        for group in np.unique(d['group']):
            ids=np.flatnonzero(d['group']==group)
            if not d['y'][ids].any() or len(ids)<2:continue
            own.append(len(groups));groups.append((d[feature][ids],d['costs'][ids],int(d['y'][ids].argmax())))
        if own:puzzles.append(own)
    k=max(len(g[0]) for g in groups);n=len(groups)
    gx=np.zeros((n,k,dim),np.float32);gc=np.zeros((n,k,2),np.float32);mask=np.zeros((n,k),bool);target=[]
    for i,(x,c,y) in enumerate(groups):
        gx[i,:len(x)]=(x-mean)/std;gc[i,:len(x)]=c;mask[i,:len(x)]=True;target.append(y)
    gx=torch.as_tensor(gx,device=device);gc=torch.as_tensor(gc,device=device)
    mask=torch.as_tensor(mask,device=device);target=torch.tensor(target,device=device)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4)
    history=[];best=None;best_score=-1.;best_nll=float('inf');started=time.perf_counter()
    def export():
        return dict(feature_version='lab-shape-query-v1' if kind=='query' else 'lab-shape-v1',
                    architecture=[dim,32,16,2],kind=kind,seed=seed,temperature=.05,
                    cost_version=cost_version,
                    loss='listwise cross entropy; puzzle-balanced groups',mean=mean.tolist(),std=std.tolist(),
                    layers=[dict(weight=m.weight.detach().cpu().tolist(),bias=m.bias.detach().cpu().tolist()) for m in model if isinstance(m,nn.Linear)],
                    parameter_count=sum(p.numel() for p in model.parameters()),device=device,
                    source_ids=[s['record']['sample']['puzzle_id'] for s in usable])
    for step in range(steps):
        picked=[rng.choice(puzzles[rng.integers(len(puzzles))]) for _ in range(64)]
        ii=torch.tensor(picked,device=device)
        if kind=='query':w=torch.softmax(model(gx[ii,0]),-1)[:,None,:]
        else:w=torch.softmax(model(gx[ii]),-1)
        logits=-(w*gc[ii]).sum(-1)/.05;logits=logits.masked_fill(~mask[ii],-1e9)
        loss=nn.functional.cross_entropy(logits,target[ii]);optimizer.zero_grad();loss.backward();optimizer.step()
        if step%100==0 or step==steps-1:
            checkpoint=export();metric=local_metrics(tune,checkpoint=checkpoint)['macro_top1']
            nll=validation_nll(tune,checkpoint)
            history.append(dict(step=step,loss=float(loss.detach().cpu()),tune_top1=metric,tune_nll=nll))
            if metric>best_score+1e-12 or (abs(metric-best_score)<1e-12 and nll<best_nll-1e-6):
                best_score=metric;best_nll=nll;best=checkpoint;best['selected_step']=step
    best.update(training_seconds=time.perf_counter()-started,history=history,training_queries=n,
                selection='maximum tuning macro neighbor Top-1; tuning NLL breaks ties, then earliest step')
    write_json(checkpoint_path,best)
    return best


def fit(out):
    train,tune=dataset(out,'train'),dataset(out,'tune')
    manifest=read_json(out/'manifest.json')
    if not train or not tune:raise ValueError('Collect the predeclared train/tuning batches first')
    grid=read_json(out/'manifest.json')['planned_alpha_grid']
    scan=[dict(alpha=a,**local_metrics(tune,alpha=a)) for a in grid]
    chosen=max(scan,key=lambda s:(s['macro_top1'],-abs(s['alpha']-.5)))
    selection=dict(stage='training',environment=environment_info(),fixed_scan=scan,
                   fixed_alpha_local=chosen['alpha'],train_oracle_top1=oracle_metrics(train),
                   tune_oracle_top1=oracle_metrics(tune),train_count=len(train),tune_count=len(tune),models=[])
    from adaptive_jigsaw.pipeline import code_hashes
    selection['source_hashes']=code_hashes()
    selection['data_protocol']=read_json(out/'manifest.json')
    write_json(out/'selection.json',selection)
    model_root=ROOT/'checkpoints'/manifest.get('checkpoint_namespace','round2');model_root.mkdir(exist_ok=True)
    for kind in ['pair','query']:
        for seed in [42,43,44]:
            path=model_root/f'{kind}_{seed}.json'
            checkpoint=fit_one(train,tune,kind,seed,path,cost_version=manifest.get('cost_version','native-ab-v1'))
            row=dict(kind=kind,seed=seed,checkpoint=str(path),tune=local_metrics(tune,checkpoint=checkpoint),
                     selected_step=checkpoint['selected_step'],training_seconds=checkpoint['training_seconds'])
            selection['models'].append(row);write_json(out/'selection.json',selection)
            print('MODEL',kind,seed,'tune',round(row['tune']['macro_top1'],4),'step',row['selected_step'],flush=True)
    means={kind:float(np.mean([r['tune']['macro_top1'] for r in selection['models'] if r['kind']==kind])) for kind in ['pair','query']}
    selected=max(['pair','query'],key=lambda k:means[k])
    selection.update(stage='frozen_before_test',selected_kind=selected,kind_tune_means=means,
                     selected_checkpoint=str(model_root/f'{selected}_42.json'),representative_seed=42,
                     test_rule='architecture by mean tuning Top-1 across 3 seeds; seed42 predesignated for whole-puzzle evaluation')
    write_json(out/'selection.json',selection)
    print('SELECTION_FROZEN',selected,'fixed alpha',chosen['alpha'],flush=True)


def whole_sample(out,item,mode,tag,alpha=None,checkpoint=None,solver_overrides=None):
    record=item['record']; sample=record['sample'];truth=record.get('targets',{})
    if item['data'] is None:
        result=dict(status=record['status'],pieces=[],error=record.get('error'),timing_seconds={})
    else:
        config=load_config('configs/baseline.yaml',random_rotation=False)
        manifest=read_json(out/'manifest.json')
        config['solver'].update(score_mode=mode,known_upright=True,extraction_workers=1,
                                timeout_seconds=90,piece_cache=str(item['path']/'pieces.pkl'))
        config['solver'].update(frontend=manifest.get('frontend','native'),keep_luminance=manifest.get('keep_luminance',False),
                                cost_version=manifest.get('cost_version','native-ab-v1'))
        if mode!='fast':config['solver']['pair_table']=str(item['path']/'edge_pairs.npz')
        if alpha is not None:config['solver']['color_weight']=float(alpha)
        if checkpoint is not None:config['solver']['checkpoint']=str(checkpoint)
        if solver_overrides:config['solver'].update(solver_overrides)
        work=out/'_solve'/record['name']/tag
        result=native_subprocess(config,item['path']/'prepared',work,out/'cache')
        remove_owned(work,out)
    if truth:
        metrics=evaluate(result.get('pieces',[]),truth,{k:0 for k in truth},execution_ok=result['status']=='ok')
    else:
        metrics=dict(pa=0.,aa=0.,em=0.,position_em=0.,valid_layout=False,
                     reason='Input download failed before targets were available')
    result.update(name=record['name'],sample=sample,mode=mode,variant=tag,alpha=alpha,metrics=metrics)
    return result


def whole_summary(records):
    return dict(count=len(records),pa=float(np.mean([r['metrics']['pa'] for r in records])),
                aa=float(np.mean([r['metrics']['aa'] for r in records])),
                position_em=float(np.mean([r['metrics']['position_em'] for r in records])),
                pose_em=float(np.mean([r['metrics']['em'] for r in records])),
                valid_layout=float(np.mean([r['metrics']['valid_layout'] for r in records])),
                successful_execution=sum(r['status']=='ok' for r in records),
                median_solve_seconds=float(np.median([r.get('timing_seconds',{}).get('solve',0) for r in records])))


def assess(out):
    selection=read_json(out/'selection.json')
    model_root=ROOT/'checkpoints'/read_json(out/'manifest.json').get('checkpoint_namespace','round2')
    if selection['stage'] not in ('frozen_before_test','assessing','completed'):raise ValueError('Fit and freeze models first')
    tune=dataset(out,'tune')
    path=out/'whole_tuning.json'
    tuning=read_json(path) if path.exists() else dict(records=[],summaries=[])
    ranked=sorted(selection['fixed_scan'],key=lambda r:(-r['macro_top1'],abs(r['alpha']-.5)))
    candidates=sorted({0.,.25,.5,.75,1.,*[float(r['alpha']) for r in ranked[:3]]})
    for alpha in candidates:
        tag=f'fixed_{alpha:.2f}'
        for item in tune:
            if any(r['name']==item['record']['name'] and r['variant']==tag for r in tuning['records']):continue
            r=whole_sample(out,item,'fixed',tag,alpha=alpha);tuning['records'].append(r);write_json(path,tuning)
        rows=[r for r in tuning['records'] if r['variant']==tag]
        summary=dict(alpha=alpha,**whole_summary(rows))
        tuning['summaries']=[s for s in tuning['summaries'] if s['alpha']!=alpha]+[summary]
        write_json(path,tuning);print('TUNE_WHOLE',alpha,summary,flush=True)
    best=max(tuning['summaries'],key=lambda r:(r['pa'],r['aa'],-abs(r['alpha']-.5)))
    path_models=out/'whole_tuning_models.json'
    model_tuning=read_json(path_models) if path_models.exists() else dict(records=[],summaries=[])
    for model in selection['models']:
        tag=f"{model['kind']}_{model['seed']}"
        for item in tune:
            if any(r['name']==item['record']['name'] and r['variant']==tag for r in model_tuning['records']):continue
            row=whole_sample(out,item,'adaptive',tag,checkpoint=model['checkpoint'])
            model_tuning['records'].append(row);write_json(path_models,model_tuning)
        summary=dict(kind=model['kind'],seed=model['seed'],**whole_summary([r for r in model_tuning['records'] if r['variant']==tag]))
        model_tuning['summaries']=[s for s in model_tuning['summaries'] if (s['kind'],s['seed'])!=(model['kind'],model['seed'])]+[summary]
        write_json(path_models,model_tuning);print('TUNE_MODEL_WHOLE',tag,summary,flush=True)
    kind_scores={kind:float(np.mean([s['pa'] for s in model_tuning['summaries'] if s['kind']==kind])) for kind in ['pair','query']}
    kind=max(['pair','query'],key=lambda k:(kind_scores[k],selection['kind_tune_means'][k]))
    selection.update(stage='assessing',fixed_alpha_whole=best['alpha'],
                     selected_kind=kind,kind_tune_whole_pa=kind_scores,
                     selected_checkpoint=str(model_root/f'{kind}_42.json'),
                     whole_alpha_rule='Top3 local validation alpha plus 0,0.25,0.5,0.75,1; choose tuning macro PA then AA then closest0.5',
                     architecture_rule='mean tuning whole-puzzle PA across3seeds; tuning local Top1 breaks ties; no test metrics used')
    write_json(out/'selection.json',selection)
    test=dataset(out,'test')
    local=dict(original=local_metrics(test,legacy=True),fixed=local_metrics(test,alpha=best['alpha']),
               color_only=local_metrics(test,alpha=1.),shape_only=local_metrics(test,alpha=0.),models=[])
    for row in selection['models']:
        checkpoint=read_json(row['checkpoint'])
        local['models'].append(dict(kind=row['kind'],seed=row['seed'],**local_metrics(test,checkpoint=checkpoint)))
    if read_json(out/'manifest.json').get('cost_version','native-ab-v1')=='native-ab-v1':
        local['old_two_source_gate']=local_metrics(test,checkpoint=read_json(ROOT/'checkpoints/adaptive_gate.json'))
    write_json(out/'test_local.json',local)
    path=out/'whole_test.json';results=read_json(path) if path.exists() else dict(records=[],summaries={})
    variants=[('fast','original_upright',None,None),('fixed','fixed',best['alpha'],None)]
    kind=selection['selected_kind']
    for seed in [42,43,44]:variants.append(('adaptive',f'adaptive_{seed}',None,model_root/f'{kind}_{seed}.json'))
    for mode,tag,alpha,checkpoint in variants:
        for item in test:
            if any(r['name']==item['record']['name'] and r['variant']==tag for r in results['records']):continue
            r=whole_sample(out,item,mode,tag,alpha,checkpoint);results['records'].append(r);write_json(path,results)
            print('TEST_WHOLE',tag,r['name'],r['status'],'PA',round(r['metrics']['pa'],4),flush=True)
        results['summaries'][tag]=whole_summary([r for r in results['records'] if r['variant']==tag]);write_json(path,results)
    selection['stage']='completed';write_json(out/'selection.json',selection)
    for item in tune+test:
        remove_owned(item['path']/'prepared',out)
        (item['path']/'pieces.pkl').unlink(missing_ok=True)
    print('ASSESSMENT_COMPLETE',results['summaries'],flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['collect','fit','assess','shape-audit','shape-activate','shape-benchmark','shape-endpoints','shape-stress','shape-confirm'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--batch-index',type=int,default=0)
    parser.add_argument('--batch-size',type=int,default=4)
    args=parser.parse_args(argv)
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    for key in ['TEMP','TMP','MPLCONFIGDIR','NUMBA_CACHE_DIR','TORCH_HOME','XDG_CACHE_HOME']:
        directory=out/'cache'/key.lower();directory.mkdir(parents=True,exist_ok=True);os.environ[key]=str(directory)
    if args.stage=='collect':collect(out,args.batch_index,args.batch_size)
    elif args.stage=='fit':fit(out)
    elif args.stage=='assess':assess(out)
    elif args.stage=='shape-audit':
        from adaptive_jigsaw.shape_study import analyze
        analyze(out)
    elif args.stage=='shape-activate':
        from adaptive_jigsaw.shape_study import activate
        activate(out)
    elif args.stage=='shape-benchmark':
        from adaptive_jigsaw.shape_study import benchmark
        benchmark(out)
    elif args.stage=='shape-endpoints':
        from adaptive_jigsaw.shape_study import endpoint_ablation
        endpoint_ablation(out)
    elif args.stage=='shape-stress':
        from adaptive_jigsaw.shape_study import stress
        stress(out)
    elif args.stage=='shape-confirm':
        from adaptive_jigsaw.shape_study import confirmation
        confirmation(out)
    return 0
