"""Solve a new unrotated JigShape input with a trained gate; no target file accepted."""
from __future__ import annotations
import argparse
import copy
import os
from pathlib import Path
import shutil
import time
from adaptive_jigsaw.common import read_json,write_json,file_hash
from adaptive_jigsaw.config import load_config
from adaptive_jigsaw.data.prepare import prepare_sample
from adaptive_jigsaw.pipeline import native_subprocess
from adaptive_jigsaw.agent import diagnose_layout,choose_without_targets
from adaptive_jigsaw.round_experiment import remove_owned


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layout',type=Path,required=True)
    parser.add_argument('--grid',type=int,required=True)
    parser.add_argument('--experiment',type=Path,required=True,help='Completed frozen weight-experiment directory')
    parser.add_argument('--output',type=Path,required=True,help='New empty directory')
    parser.add_argument('--budget-seconds',type=int,default=180)
    parser.add_argument('--no-fallback',action='store_true')
    args=parser.parse_args(argv)
    out=args.output.resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError('Choose a new empty output directory')
    out.mkdir(parents=True,exist_ok=True);runtime=out/'_runtime';runtime.mkdir()
    for key in ['TEMP','TMP','MPLCONFIGDIR','NUMBA_CACHE_DIR','TORCH_HOME','XDG_CACHE_HOME']:
        directory=runtime/key.lower();directory.mkdir(exist_ok=True);os.environ[key]=str(directory)
    manifest=read_json(args.experiment/'manifest.json');selection=read_json(args.experiment/'selection.json')
    config=load_config('configs/baseline.yaml',random_rotation=False)
    config['solver'].update(score_mode='fast',known_upright=True,capture_pairs=True,capture_all_pairs=True,
                            extract_only=True,extraction_workers=4,piece_cache=str(runtime/'pieces.pkl'),
                            timeout_seconds=args.budget_seconds,frontend=manifest.get('frontend','native'),
                            keep_luminance=manifest.get('keep_luminance',False),cost_version=manifest.get('cost_version','native-ab-v1'))
    started=time.perf_counter();attempts=[]
    report=dict(input_sha256=file_hash(args.layout),grid=args.grid,task='known-upright input',
                checkpoint=selection['selected_checkpoint'],checkpoint_sha256=file_hash(selection['selected_checkpoint']),
                frontend=config['solver']['frontend'],cost_version=config['solver']['cost_version'],
                fixed_alpha=selection['fixed_alpha_whole'],targets_used=False)
    try:
        prepare_sample(args.layout,runtime/'prepared',args.grid,config['preprocessing'],manifest['seed'])
        collection=native_subprocess(config,runtime/'prepared',runtime/'collect',runtime/'cache')
        report['collection_status']=collection['status'];report['collection_timing']=collection.get('timing_seconds')
        if collection['status']!='ok':
            report.update(status=collection['status'],error=collection.get('error'),pieces=[])
        else:
            table=runtime/'collect/runtime/pairs.npz'
            for mode in ['adaptive','fixed','fast']:
                if mode!='adaptive' and args.no_fallback:break
                if time.perf_counter()-started>args.budget_seconds-5:break
                cfg=copy.deepcopy(config)
                cfg['solver'].update(score_mode=mode,capture_pairs=False,capture_all_pairs=False,extract_only=False,
                                     timeout_seconds=max(5,int(args.budget_seconds-(time.perf_counter()-started))),
                                     pair_table=str(table),checkpoint=selection['selected_checkpoint'],
                                     color_weight=selection['fixed_alpha_whole'])
                result=native_subprocess(cfg,runtime/'prepared',runtime/mode,runtime/'cache')
                result.update(name=mode,mode=mode,sample=dict(grid_size=args.grid))
                result['diagnostics']=diagnose_layout(result.get('pieces',[]),args.grid)
                attempts.append(result)
                if result['status']=='ok' and result['diagnostics']['position_layout_consistent']:break
            decision=choose_without_targets(attempts)
            if decision is None:report.update(status='solve_failed',pieces=[])
            else:
                chosen=next(a for a in attempts if a['name']==decision['record'])
                report.update(status=chosen['status'],pieces=chosen['pieces'],decision=decision,
                              position_layout_consistent=chosen['diagnostics']['position_layout_consistent'])
            report['attempts']=attempts
    except Exception:
        import traceback
        report.update(status='failed',error=traceback.format_exc(),pieces=[])
    finally:
        report['total_seconds']=time.perf_counter()-started
        write_json(out/'result.json',report)
        remove_owned(runtime,out)
    print({key:report.get(key) for key in ['status','position_layout_consistent','targets_used','total_seconds']},flush=True)
    return 0 if report['status']=='ok' else 1
