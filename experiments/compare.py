"""Run frozen CNN variants and the selective controller on identical layouts."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
MINI = HERE.parent/'AutoJigsaw-mini'
BASE = HERE.parent/'baseline-local'
RAW = BASE/'data/raw/JigShape'
sys.path[:0] = [str(MINI),str(MINI/'src')]
os.environ.update(MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                  NUMBA_CACHE_DIR=str(HERE/'cache/numba'), MPLCONFIGDIR=str(HERE/'cache/mpl'))
import cv2
import numpy as np
import torch
from autojigsaw.data_stream import extract_layout
from autojigsaw.network import JigsawNetwork
from autojigsaw.assembly import static_search, add_swap_candidates, rerank
from adaptive_jigsaw.features.seam import cost_tensor
from reason import deliberate

metric_spec = importlib.util.spec_from_file_location('original_metrics', BASE/'src/adaptive_jigsaw/evaluation/metrics.py')
metrics = importlib.util.module_from_spec(metric_spec)
metric_spec.loader.exec_module(metrics)
METHODS = ['fixed','sum','mlp','transformer','gate','quick','controller']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, row):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(row,ensure_ascii=False,allow_nan=False,default=lambda value:value.item()),encoding='utf-8')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    validation = read(HERE/'validation180.json')
    yield from validation
    for grid in (4,8,16):
        manifest = read(BASE/f'configs/jigshape_train500_grid{grid}_frame_v1.json')
        files = {item['path']:item for item in manifest['files']}
        for source in manifest['sample_ids']:
            folder = f'train/grid_{grid}x{grid}/{source}'
            yield dict(grid=grid, source=source, split='train',layout_sha256=files[folder+'/layout.png']['sha256'],
                       truth_blob=files[folder+'/ground_truth.json']['git_blob_sha1'])


def predict(model, layout, grid):
    started = time.perf_counter()
    features, geometry = extract_layout(layout,grid)
    state = model.score_static(features)
    times = dict(shared=time.perf_counter()-started)
    answers = {}
    for mode in ['fixed','gate']:
        values = -state.scores[mode].cpu().numpy()
        tick = time.perf_counter()
        try:
            original, candidates, table = static_search(geometry,values)
        except (ValueError, IndexError, RuntimeError) as error:
            traceback.print_exc()
            original = dict(status='solve_failed',pieces=[],error=str(error),zolver_trace=[])
            candidates, table = [], None
        times[mode] = time.perf_counter()-tick
        if any('Error:' in str(item.get('error')) and 'ModuleNotFound' in str(item.get('error')) for item in original['zolver_trace']):
            raise ImportError(original['zolver_trace'])
        answers[mode] = original
        if mode == 'fixed':
            tick = time.perf_counter()
            proposals = add_swap_candidates(candidates, table, geometry['kinds'],12) if candidates else []
            times['proposals'] = time.perf_counter()-tick
            for kind in ('sum','mlp','transformer'):
                tick = time.perf_counter()
                try:
                    answers[kind] = rerank(model,state,proposals,static='fixed',mode=kind) or original
                except (ValueError, IndexError, RuntimeError) as error:
                    traceback.print_exc()
                    answers[kind] = dict(status='solve_failed',pieces=[],error=str(error))
                times[kind] = time.perf_counter()-tick
        else:
            tick = time.perf_counter()
            independent = cost_tensor(geometry['identities'],values,len(geometry['kinds']))
            try:
                answers['quick'], answers['controller'], trace = deliberate(geometry,values,independent)
            except (ValueError, IndexError, KeyError, RuntimeError) as error:
                traceback.print_exc()
                answers['quick'] = answers['controller'] = dict(status='solve_failed',pieces=[],error=str(error))
                trace = dict(actions=['error'],error=str(error))
            times['controller'] = time.perf_counter()-tick
    predictions = {}
    for name, answer in answers.items():
        pieces = answer['pieces']
        if pieces:
            top = min(piece['row'] for piece in pieces)
            left = min(piece['col'] for piece in pieces)
            pieces = [dict(piece,row=int(piece['row']-top),col=int(piece['col']-left)) for piece in pieces]
        predictions[name] = dict(status=answer['status'], pieces=pieces, variant=answer.get('variant'),error=answer.get('error'))
    return dict(predictions=predictions,seconds=times,trace=trace,proposals=len(proposals),
                zolver_trace=answers['gate']['zolver_trace'])


def evaluate(spec, folder, record):
    raw = (folder/'ground_truth.json').read_bytes()
    if 'truth_blob' in spec:
        assert hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest() == spec['truth_blob']
    else:
        assert hashlib.sha256(raw).hexdigest() == spec['ground_truth_sha256']
    data = json.loads(raw)
    grid = spec['grid']
    assert (data['instance_id'],data['grid_size']) == (spec['source'],grid)
    truth = dict(grid_shape=[grid,grid],pieces=[dict(piece_id=key,row=pos[0],col=pos[1])
                 for key,pos in data['id_to_position'].items()])
    assert len(truth['pieces']) == grid**2 and metrics.validate_layout(truth['pieces'],truth)[0]['valid_layout']
    scores = {}
    for name in METHODS:
        answer = record['predictions'][name]
        result = metrics.score(answer['pieces'],truth,answer['status'])
        scores[name] = dict(hits=result['correct_positions'],em=result['exact_match'],valid=result['valid_layout'])
    return scores


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',default='comparison')
    parser.add_argument('--limit',type=int)
    parser.add_argument('--split',choices=['train','validation'])
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(41017)
    checkpoint = MINI/'weights/chosen.pt'
    assert digest(checkpoint) == read(MINI/'weights/SHA256.json')[checkpoint.name]
    model = JigsawNetwork()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['network_state'],strict=True)
    model.eval()
    root = HERE/'results'/args.out
    root.mkdir(exist_ok=True,parents=True)
    settings = dict(checkpoint=digest(checkpoint),controller=digest(HERE/'reason.py'),driver=digest(Path(__file__)),
                    torch=torch.__version__,opencv=cv2.__version__,numpy=np.__version__,python=sys.version,methods=METHODS)
    if (root/'settings.json').exists() and read(root/'settings.json') != settings:
        raise ValueError('Use a new output directory after changes')
    save(root/'settings.json',settings)
    for index, spec in enumerate(inputs()):
        if args.split and spec['split'] != args.split:
            continue
        if args.limit is not None and index >= args.limit:
            break
        grid, source, split = spec['grid'],spec['source'],spec['split']
        folder = RAW/split/f'grid_{grid}x{grid}'/source
        target = root/f'{split}-{grid}-{source}.json'
        if target.exists():
            record = read(target)
            assert record['spec'] == spec
            if 'scores' in record:
                continue
        else:
            assert digest(folder/'layout.png') == spec['layout_sha256']
            try:
                record = predict(model,folder/'layout.png',grid)
            except (ImportError,MemoryError):
                raise
            except Exception:
                traceback.print_exc()
                if index < 3:
                    raise
                record = dict(error=traceback.format_exc(), predictions={name:dict(status='solve_failed',pieces=[]) for name in METHODS})
            record['spec'] = spec
            save(target,record)
        record['scores'] = evaluate(spec,folder,record)
        save(target,record)
        print(index+1,split,grid,source,[entry['hits'] for entry in record['scores'].values()],record.get('trace',{}).get('actions'),flush=True)


if __name__ == '__main__':
    main()
