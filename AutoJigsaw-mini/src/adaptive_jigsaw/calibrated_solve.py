"""Optional round-seven border-calibrated reconstruction; round-six default preserved."""
import argparse,os,time
from pathlib import Path
from adaptive_jigsaw.config import ROOT
from adaptive_jigsaw.common import read_json,write_json,file_hash


def run(layout,grid,checkpoint=None):
    from adaptive_jigsaw.features.calibrated_seam import extract
    VERSION="seam-border-calibration-v1"
    from adaptive_jigsaw.features.seam import candidate_features
    from adaptive_jigsaw.solvers.accurate import accurate
    started=time.perf_counter();data=extract(layout,grid);extraction=time.perf_counter()-started
    t=time.perf_counter();data['x'],data['identities']=candidate_features(data);features=time.perf_counter()-t
    result=accurate(data,checkpoint);pieces=result['pieces'];coords={(p['row'],p['col']) for p in pieces};ids={p['piece_id'] for p in pieces}
    valid=len(pieces)==grid*grid and len(coords)==grid*grid and ids=={str(i) for i in range(grid*grid)}
    if valid:
        rows=[p['row'] for p in pieces];cols=[p['col'] for p in pieces];valid=max(rows)-min(rows)==grid-1 and max(cols)-min(cols)==grid-1
    result['border_changes']=data['border_changes'].tolist()
    result.update(valid_layout=bool(valid),grid=grid,known_upright=True,feature_version=VERSION,model_seed=checkpoint['seed'] if checkpoint else None,repaired_piece_ids=data['repaired_piece_ids'].tolist(),extraction_seconds=extraction,feature_seconds=features,input_to_layout_seconds=time.perf_counter()-started,input_sha256=file_hash(layout))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--layout',type=Path,required=True);p.add_argument('--grid',type=int,choices=[4,8,12,16],required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--checkpoint',type=Path);p.add_argument('--traditional',action='store_true');a=p.parse_args()
    cache=ROOT/'work/round7/runtime';cache.mkdir(parents=True,exist_ok=True)
    for key in ['NUMBA_CACHE_DIR','MPLCONFIGDIR','ZOLVER_TEMP_DIR']:os.environ[key]=str(cache)
    checkpoint=a.checkpoint
    if checkpoint is None and not a.traditional:checkpoint=ROOT/read_json(ROOT/'configs/round6_selected.json')['checkpoint']
    ck=None if a.traditional else read_json(checkpoint)
    if ck and len(ck['mean']) not in [48,96]:raise ValueError('Expected a 48- or 96-feature seam checkpoint')
    result=run(a.layout,a.grid,ck);result['checkpoint_sha256']=file_hash(checkpoint) if checkpoint else None;write_json(a.output,result)
    print(f"{result['status']}: legal_grid={result['valid_layout']}, {result['input_to_layout_seconds']:.3f}s; {a.output}")
    return int(result['status']!='ok' or not result['valid_layout'])
