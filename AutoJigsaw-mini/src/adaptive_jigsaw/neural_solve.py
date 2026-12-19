"""Single input learned Zolver runner. No target file is accepted or read."""
import argparse,os,time
from pathlib import Path
from adaptive_jigsaw.config import ROOT
from adaptive_jigsaw.common import read_json,write_json,file_hash


def run(layout,grid,checkpoint=None,mode='enhanced'):
    from adaptive_jigsaw.features.seam import extract,refine_types,candidate_features,cost_tensor
    from adaptive_jigsaw.neural_experiment import predict,baseline
    from adaptive_jigsaw.solvers.neural_zolver import hybrid
    from adaptive_jigsaw.solvers.table_zolver import solve
    import numpy as np
    started=time.perf_counter();data=refine_types(extract(layout,grid));extraction=time.perf_counter()-started
    ts=time.perf_counter();data['x'],data['identities']=candidate_features(data);features=time.perf_counter()-ts
    if checkpoint and checkpoint['feature_version']!='seam-rgb-gradient-robust-v1':raise ValueError('Use a round4_refined checkpoint with the robust frontend')
    if mode=='enhanced':
        from adaptive_jigsaw.solvers.neural_search import enhanced
        result=enhanced(data,checkpoint)
    elif mode=='hybrid':result=hybrid(data,checkpoint)
    else:
        ts=time.perf_counter();values=np.logaddexp(0,-predict(data['x'],checkpoint)) if checkpoint else baseline(data['x'],'color')
        costs=cost_tensor(data['identities'],values,len(data['kinds']));scoring=time.perf_counter()-ts
        result=solve(data,costs);result['scoring_seconds']=scoring
    pieces=result['pieces']; positions={(p['row'],p['col']) for p in pieces}; ids={p['piece_id'] for p in pieces}
    valid=len(pieces)==grid*grid and len(positions)==grid*grid and ids=={str(i) for i in range(grid*grid)}
    if valid:
        rows=[p['row'] for p in pieces];cols=[p['col'] for p in pieces]
        valid=max(rows)-min(rows)==grid-1 and max(cols)-min(cols)==grid-1
    result['valid_layout']=bool(valid)
    result.update(grid=grid,mode=mode,model_seed=checkpoint['seed'] if checkpoint else None,input_sha256=file_hash(layout),known_upright=True,extraction_seconds=extraction,feature_seconds=features,input_to_layout_seconds=time.perf_counter()-started)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--layout',type=Path,required=True);p.add_argument('--grid',type=int,choices=[4,8,12,16],required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/round4_refined/seam_42.json');p.add_argument('--traditional',action='store_true');p.add_argument('--mode',choices=['fast','hybrid','enhanced'],default='enhanced');a=p.parse_args()
    cache=ROOT/'work/round4/runtime';cache.mkdir(parents=True,exist_ok=True)
    for key in ['NUMBA_CACHE_DIR','MPLCONFIGDIR','ZOLVER_TEMP_DIR']:os.environ[key]=str(cache)
    ck=None if a.traditional else read_json(a.checkpoint)
    result=run(a.layout,a.grid,ck,a.mode);write_json(a.output,result)
    print(f"{result['status']}: {len(result['pieces'])} pieces, legal_grid={result['valid_layout']}, {result['input_to_layout_seconds']:.3f}s; {a.output}")
    return 0 if result['status']=='ok' and result['valid_layout'] else 1


