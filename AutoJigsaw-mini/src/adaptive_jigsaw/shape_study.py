"""Audit color/shape complementarity before spending compute on a new gate."""
from pathlib import Path
import shutil
import numpy as np
from adaptive_jigsaw.common import read_json,write_json
from adaptive_jigsaw.round_experiment import dataset,local_metrics,whole_sample,whole_summary
from adaptive_jigsaw.config import ROOT

VARIANTS=['threshold5','profile_rms','chamfer']

def shape_columns(item):
    raw=dict(np.load(item['path']/'edge_pairs.npz'))
    continuous=raw['shape_continuous']
    return [raw['costs'][:,1],.8*continuous[:,0]+.2*np.minimum(continuous[:,2],1),
            .8*continuous[:,1]+.2*np.minimum(continuous[:,2],1)]


def transformed(items,index,color_scale,shape_scale):
    result=[]
    for item in items:
        new=dict(item)
        if item['data'] is not None:
            data={k:v.copy() for k,v in item['data'].items()}
            shape=shape_columns(item)[index]
            data['costs']=np.column_stack((data['costs'][:,0]/color_scale,np.tile(shape,2)/shape_scale)).astype(np.float32)
            new['data']=data
        result.append(new)
    return result


def query_diagnostics(items,alphas,gap_threshold):
    per=[];hard=[];color_wrong=[];constant=0;queries=0;correct_shape_tie=0.;k_values=[]
    oracle_count=unique_count=0
    for item in items:
        g=item['record']['sample']['grid_size'];expected=4*g*(g-1)
        d=item['data'];oracle=unique=0
        if d is not None:
            for group in np.unique(d['group']):
                ii=np.flatnonzero(d['group']==group)
                if not d['y'][ii].any():continue
                c=d['costs'][ii];y=d['y'][ii].astype(bool)
                queries+=1;k_values.append(len(ii));s=c[:,1].astype(float)
                constant+=np.ptp(s)<1e-8
                ties=np.isclose(s,s.min(),atol=1e-8,rtol=0.)
                chance=float(y[ties].sum()/ties.sum());correct_shape_tie+=chance
                color_hit=int(y[c[:,0].argmin()]);shape_hit=int(y[s.argmin()])
                ordered=np.sort(c[:,0]);gap=ordered[1]-ordered[0] if len(ordered)>1 else 0.
                if gap<=gap_threshold:hard.append((color_hit,shape_hit,chance))
                if not color_hit:color_wrong.append((shape_hit,chance))
                fused=alphas[:,None]*c[None,:,0]+(1-alphas[:,None])*c[None,:,1]
                oracle+=bool(y[fused.argmin(axis=1)].any())
                neg=fused[:,~y].min(axis=1) if (~y).any() else np.full(len(alphas),np.inf)
                pos=fused[:,y].min(axis=1)
                unique+=bool((pos<neg-1e-8).any())
        per.append((oracle/expected,unique/expected));oracle_count+=oracle;unique_count+=unique
    return dict(query_oracle=float(np.mean([v[0] for v in per])),unique_oracle=float(np.mean([v[1] for v in per])),
                covered_queries=queries,shape_constant_fraction=constant/max(queries,1),
                shape_tie_aware_top1=correct_shape_tie/max(queries,1),
                random_candidate_chance=float(np.mean([1/k for k in k_values])) if k_values else 0.,
                color_ambiguous_queries=len(hard),
                ambiguous_color_top1=float(np.mean([v[0] for v in hard])) if hard else None,
                ambiguous_shape_top1=float(np.mean([v[1] for v in hard])) if hard else None,
                ambiguous_shape_tie_aware=float(np.mean([v[2] for v in hard])) if hard else None,
                color_wrong_queries=len(color_wrong),shape_rescues_color_wrong=sum(v[0] for v in color_wrong))


def geometry_summary(items):
    result=[]
    for item in items:
        path=item['path']/'geometry.npz'
        if not path.exists():continue
        d=dict(np.load(path));ids=d['identities'];curves=d['curves'];counts={}
        for ident,curve in zip(ids,curves):
            if ident[2]==2:continue
            value=np.round(curve,6);value[np.abs(value)<.5e-6]=0
            key=(int(ident[2]),value.tobytes());counts[key]=counts.get(key,0)+1
        total=sum(counts.values());ordered=sorted(counts.values(),reverse=True)
        result.append(dict(name=item['record']['name'],nonflat_edges=total,unique_profiles=len(counts),
                           top2_profile_fraction=sum(ordered[:2])/max(total,1)))
    return result


def analyze(out):
    out=Path(out);manifest=read_json(out/'manifest.json')
    train,tune=dataset(out,'train'),dataset(out,'tune')
    color_values=np.concatenate([v['data']['costs'][:,0] for v in train if v['data'] is not None])
    color_scale=max(float(np.quantile(color_values,.95)),.01)
    gaps=[]
    for item in train:
        d=item['data']
        if d is None:continue
        for group in np.unique(d['group']):
            c=np.sort(d['costs'][d['group']==group,0])/color_scale
            if len(c)>1:gaps.append(c[1]-c[0])
    threshold=float(np.quantile(gaps,.25));rows=[]
    for index,name in enumerate(VARIANTS):
        shape=np.concatenate([shape_columns(v)[index] for v in train if v['data'] is not None])
        scale=max(float(np.quantile(shape,.95)),.005)
        tr=transformed(train,index,color_scale,scale);va=transformed(tune,index,color_scale,scale)
        grid=[dict(alpha=float(a),**local_metrics(va,alpha=float(a))) for a in np.linspace(0,1,21)]
        best=max(grid,key=lambda r:(r['macro_top1'],-abs(r['alpha']-.5)))
        row=dict(name=name,index=index,color_scale=color_scale,shape_scale=scale,
                 shape_raw95=float(np.quantile(shape,.95)),tune_fixed_scan=grid,best_fixed=best,
                 training=query_diagnostics(tr,np.linspace(0,1,101),threshold),
                 tuning=query_diagnostics(va,np.linspace(0,1,101),threshold))
        row['unique_oracle_margin']=row['tuning']['unique_oracle']-best['macro_top1']
        rows.append(row)
        print('SHAPE',name,'fixed',round(best['macro_top1'],4),'unique_oracle',round(row['tuning']['unique_oracle'],4),
              'constant',round(row['training']['shape_constant_fraction'],4),flush=True)
    chosen=max(rows,key=lambda r:(r['best_fixed']['macro_top1'],r['tuning']['unique_oracle'],-r['index']))
    output=dict(protocol=manifest['protocol'],color_gap_threshold=threshold,variants=rows,
                selected=chosen['name'],training_warranted=chosen['unique_oracle_margin']>=.01,
                geometry=geometry_summary(train+tune),test_metrics_accessed=False)
    write_json(out/'shape_analysis.json',output)
    print('SELECTED',chosen['name'],'TRAINING_WARRANTED',output['training_warranted'],flush=True)
    return output


def activate(out):
    out=Path(out);analysis=read_json(out/'shape_analysis.json');m=read_json(out/'manifest.json')
    selected=next(v for v in analysis['variants'] if v['name']==analysis['selected'])
    # Deterministic transformation of test inputs uses only training scales; labels are not inspected.
    for path in sorted((out/'samples').glob('*/sample.json')):
        folder=path.parent
        if not (folder/'edge_pairs.npz').exists():continue
        raw=dict(np.load(folder/'edge_pairs.npz'));data=dict(np.load(folder/'pairs.npz'))
        if not (folder/'edge_pairs_raw.npz').exists():
            shutil.copyfile(folder/'edge_pairs.npz',folder/'edge_pairs_raw.npz')
            shutil.copyfile(folder/'pairs.npz',folder/'pairs_raw.npz')
        else:
            raw=dict(np.load(folder/'edge_pairs_raw.npz'));data=dict(np.load(folder/'pairs_raw.npz'))
        continuous=raw['shape_continuous']
        variants=[raw['costs'][:,1],.8*continuous[:,0]+.2*np.minimum(continuous[:,2],1),
                  .8*continuous[:,1]+.2*np.minimum(continuous[:,2],1)]
        shape=variants[selected['index']]/selected['shape_scale']
        raw['costs']=np.column_stack((raw['costs'][:,0]/selected['color_scale'],shape)).astype(np.float32)
        data['costs']=np.tile(raw['costs'],(2,1))
        np.savez_compressed(folder/'edge_pairs.npz',**raw);np.savez_compressed(folder/'pairs.npz',**data)
    m.update(selected_shape=selected['name'],cost_version='roi-fullLab-shape-'+selected['name']+'-v1',normalization=dict(color=selected['color_scale'],shape=selected['shape_scale']))
    write_json(out/'manifest.json',m)
    return m


def make_tables(out,analysis):
    for path in (out/'samples').glob('*/edge_pairs.npz'):
        raw=dict(np.load(path));continuous=raw['shape_continuous']
        shapes=[raw['costs'][:,1],.8*continuous[:,0]+.2*np.minimum(continuous[:,2],1),
                .8*continuous[:,1]+.2*np.minimum(continuous[:,2],1)]
        for row,shape in zip(analysis['variants'],shapes):
            values={k:v for k,v in raw.items()}
            values['costs']=np.column_stack((raw['costs'][:,0]/row['color_scale'],shape/row['shape_scale'])).astype(np.float32)
            np.savez_compressed(path.parent/f"edge_pairs_{row['name']}.npz",**values)


def benchmark(out):
    out=Path(out);analysis=read_json(out/'shape_analysis.json')
    if analysis['training_warranted']:raise ValueError('This benchmark stage is for the predeclared no-new-training branch')
    make_tables(out,analysis);tune=dataset(out,'tune')
    path=out/'shape_whole_tuning.json';report=read_json(path) if path.exists() else dict(records=[],summaries=[])
    names=['raw_threshold5']+VARIANTS
    for name in names:
        for alpha in [0.,.25,.5,.75,1.]:
            tag=f'{name}_{alpha:.2f}'
            filename='edge_pairs.npz' if name=='raw_threshold5' else f'edge_pairs_{name}.npz'
            for item in tune:
                if any(r['name']==item['record']['name'] and r['variant']==tag for r in report['records']):continue
                result=whole_sample(out,item,'fixed',tag,alpha=alpha,solver_overrides=dict(pair_table=str(item['path']/filename)))
                report['records'].append(result);write_json(path,report)
            rows=[r for r in report['records'] if r['variant']==tag]
            summary=dict(shape=name,alpha=alpha,**whole_summary(rows))
            report['summaries']=[s for s in report['summaries'] if (s['shape'],s['alpha'])!=(name,alpha)]+[summary]
            write_json(path,report);print('TUNE',name,alpha,'PA',round(summary['pa'],4),'EM',summary['position_em'],flush=True)
    chosen={name:max([r for r in report['summaries'] if r['shape']==name],key=lambda r:(r['pa'],r['aa'],-abs(r['alpha']-.5))) for name in names}
    best=max(VARIANTS,key=lambda name:(chosen[name]['pa'],chosen[name]['aa'],-VARIANTS.index(name)))
    selection=dict(stage='frozen_before_new_test',fixed_choices=chosen,best_shape=best,new_training=False,
                   reason='No unique-minimum query-oracle gain on tuning set; preserve existing frozen learned gate',
                   frozen_gate_namespace='round2_roi',frozen_gate_kind='pair',seeds=[42,43,44],
                   scaling_source='training sources only',test_sources='8 new source IDs excluded from all previous experiments')
    write_json(out/'shape_selection.json',selection)
    # Test labels are not scored until all descriptor and alpha choices are frozen above.
    test=dataset(out,'test');local={}
    for name in names:
        row=next(v for v in analysis['variants'] if v['name']==('threshold5' if name=='raw_threshold5' else name))
        values=test if name=='raw_threshold5' else transformed(test,row['index'],row['color_scale'],row['shape_scale'])
        local[name]=dict(fixed=local_metrics(values,alpha=chosen[name]['alpha']),
                        diagnostics=query_diagnostics(values,np.linspace(0,1,101),analysis['color_gap_threshold']*(row['color_scale'] if name=='raw_threshold5' else 1.)))
    from adaptive_jigsaw.matching.adaptive import predict_weights
    local['frozen_models']=[]
    for seed in [42,43,44]:
        checkpoint=read_json(ROOT/f'checkpoints/round2_roi/pair_{seed}.json')
        local['frozen_models'].append(dict(seed=seed,**local_metrics(test,checkpoint=checkpoint)))
    write_json(out/'shape_test_local.json',local)
    path=out/'shape_whole_test.json';result=read_json(path) if path.exists() else dict(records=[],summaries={})
    jobs=[('fast','original_formula_roi',None,None,None)]
    jobs += [('fixed',name,chosen[name]['alpha'],None,('edge_pairs.npz' if name=='raw_threshold5' else f'edge_pairs_{name}.npz')) for name in names]
    jobs += [('adaptive',f'frozen_gate_{seed}',None,ROOT/f'checkpoints/round2_roi/pair_{seed}.json','edge_pairs.npz') for seed in [42,43,44]]
    # An additional true original-pipeline reference; native extraction is not borrowed from ROI caches.
    jobs += [('original','pure_native_zolver',None,None,None)]
    for mode,tag,alpha,checkpoint,filename in jobs:
        for item in test:
            if any(r['name']==item['record']['name'] and r['variant']==tag for r in result['records']):continue
            overrides=dict(cost_version='roi-fullLab-v1')
            if filename:overrides['pair_table']=str(item['path']/filename)
            if mode=='original':overrides.update(frontend='native',known_upright=False,keep_luminance=False,piece_cache=None,extraction_workers=4,timeout_seconds=120)
            row=whole_sample(out,item,mode,tag,alpha,checkpoint,overrides)
            result['records'].append(row);write_json(path,result)
            print('TEST',tag,row['name'],row['status'],'PA',round(row['metrics']['pa'],4),flush=True)
        result['summaries'][tag]=whole_summary([r for r in result['records'] if r['variant']==tag]);write_json(path,result)
    selection['stage']='completed';write_json(out/'shape_selection.json',selection)
    print('BENCHMARK_COMPLETE',result['summaries'],flush=True)


def endpoint_ablation(out):
    """Pre-fixed endpoints, reported as ablations rather than test-selected parameters."""
    out=Path(out);path=out/'endpoint_ablation.json'
    report=read_json(path) if path.exists() else dict(records=[],summaries={})
    for alpha,name in [(0.,'shape_soft_cost_only'),(1.,'color_soft_cost_only')]:
        for item in dataset(out,'test'):
            if any(r['name']==item['record']['name'] and r['variant']==name for r in report['records']):continue
            row=whole_sample(out,item,'fixed',name,alpha=alpha,solver_overrides=dict(pair_table=str(item['path']/'edge_pairs.npz')))
            report['records'].append(row);write_json(path,report)
        report['summaries'][name]=whole_summary([r for r in report['records'] if r['variant']==name]);write_json(path,report)
        print('ENDPOINT',name,report['summaries'][name],flush=True)
    return report


def stress(out):
    """Frozen-parameter size generalization on old12/16 diagnostics, not new test scores."""
    import copy
    from adaptive_jigsaw.config import load_config
    from adaptive_jigsaw.data.prepare import prepare_sample
    from adaptive_jigsaw.data.jigshape import load_ground_truth
    from adaptive_jigsaw.pipeline import native_subprocess
    from adaptive_jigsaw.models.weight_net import labeled_pairs
    from adaptive_jigsaw.round_experiment import remove_owned
    out=Path(out);selection=read_json(out/'shape_selection.json');analysis=read_json(out/'shape_analysis.json')
    path=out/'stress_results.json';report=read_json(path) if path.exists() else dict(records=[])
    old=read_json(out.parent/'summary.json')
    for grid in [12,16]:
        sample=next(s for s in old['samples'] if s['grid_size']==grid)
        dest=out/'stress'/str(grid);dest.mkdir(parents=True,exist_ok=True)
        if any(r['sample']['grid_size']==grid for r in report['records']):continue
        config=load_config('configs/baseline.yaml',random_rotation=False)
        prepare_sample(out.parent/f'{grid}x{grid}/layout.png',dest/'prepared',grid,config['preprocessing'],20261104)
        config['solver'].update(score_mode='fast',known_upright=True,frontend='jigshape_roi',keep_luminance=True,
                                capture_pairs=True,capture_all_pairs=True,shape_audit=True,extract_only=True,
                                piece_cache=str(dest/'pieces.pkl'),timeout_seconds=180,extraction_workers=1)
        collected=native_subprocess(config,dest/'prepared',dest/'collect',out/'cache')
        truth=load_ground_truth(out.parent/f'{grid}x{grid}/ground_truth.json',grid)
        record=dict(name=f'stress_{grid}',sample={**sample,'role':'diagnostic'},targets=truth,status=collected['status'])
        write_json(dest/'sample.json',record)
        if collected['status']!='ok':
            report['records'].append(dict(**record,error=collected.get('error')));write_json(path,report);continue
        raw_path=dest/'collect/runtime/pairs.npz';raw=dict(np.load(raw_path))
        np.savez_compressed(dest/'edge_pairs.npz',**raw)
        pairs=labeled_pairs(raw_path,truth,grid);np.savez_compressed(dest/'pairs.npz',**pairs)
        item=dict(record=record,path=dest,data=pairs)
        chosen=selection['best_shape'];spec=next(r for r in analysis['variants'] if r['name']==chosen)
        columns=shape_columns(item);values={k:v for k,v in raw.items()}
        values['costs']=np.column_stack((raw['costs'][:,0]/spec['color_scale'],columns[spec['index']]/spec['shape_scale'])).astype(np.float32)
        np.savez_compressed(dest/'edge_pairs_selected.npz',**values)
        jobs=[('fast','original_formula_roi',None,None,'edge_pairs.npz'),
              ('fixed','raw_fixed',selection['fixed_choices']['raw_threshold5']['alpha'],None,'edge_pairs.npz'),
              ('adaptive','frozen_gate42',None,ROOT/'checkpoints/round2_roi/pair_42.json','edge_pairs.npz'),
              ('fixed','selected_contour',selection['fixed_choices'][chosen]['alpha'],None,'edge_pairs_selected.npz')]
        for mode,tag,alpha,checkpoint,filename in jobs:
            row=whole_sample(out,item,mode,tag,alpha,checkpoint,dict(pair_table=str(dest/filename),cost_version='roi-fullLab-v1',timeout_seconds=180))
            row['collection_timing']=collected.get('timing_seconds');report['records'].append(row);write_json(path,report)
            print('STRESS',grid,tag,row['status'],'PA',row['metrics']['pa'],'EM',row['metrics']['position_em'],flush=True)
        remove_owned(dest/'collect',out);remove_owned(dest/'prepared',out);(dest/'pieces.pkl').unlink(missing_ok=True)
    return report


def confirmation(out):
    """Independent extra sources, without any new parameter/model selection."""
    out=Path(out);manifest=read_json(out/'manifest.json');parent=out.parent/manifest['confirmation_of']
    selection=manifest['frozen_selection'];analysis=read_json(parent/'shape_analysis.json')
    make_tables(out,analysis);test=dataset(out,'test')
    path=out/'confirmation_results.json';report=read_json(path) if path.exists() else dict(records=[],summaries={},parameters_frozen=True)
    shape=selection['best_shape'];alpha_shape=selection['fixed_choices'][shape]['alpha']
    jobs=[('fast','original_formula_roi',None,None,None),
          ('fixed','raw_threshold5',selection['fixed_choices']['raw_threshold5']['alpha'],None,'edge_pairs.npz'),
          ('fixed','color_soft_cost_only',1.,None,'edge_pairs.npz')]
    jobs += [('adaptive',f'frozen_gate_{seed}',None,ROOT/f'checkpoints/round2_roi/pair_{seed}.json','edge_pairs.npz') for seed in [42,43,44]]
    jobs += [('fixed','selected_contour',alpha_shape,None,f'edge_pairs_{shape}.npz'),
             ('original','pure_native_zolver',None,None,None)]
    for mode,tag,alpha,checkpoint,filename in jobs:
        for item in test:
            if any(r['name']==item['record']['name'] and r['variant']==tag for r in report['records']):continue
            overrides=dict(cost_version='roi-fullLab-v1')
            if filename:overrides['pair_table']=str(item['path']/filename)
            if mode=='original':overrides.update(frontend='native',known_upright=False,keep_luminance=False,piece_cache=None,extraction_workers=4,timeout_seconds=120)
            row=whole_sample(out,item,mode,tag,alpha,checkpoint,overrides)
            report['records'].append(row);write_json(path,report)
            print('CONFIRM',tag,row['name'],row['status'],'PA',round(row['metrics']['pa'],4),flush=True)
        report['summaries'][tag]=whole_summary([r for r in report['records'] if r['variant']==tag]);write_json(path,report)
    report['stage']='completed';write_json(path,report)
    return report
