"""Freeze previously unused validation IDs, then evaluate the two fixed policies."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import json
import sys
import time
from holdout import fetch, BASE, MINI, RAW

HERE = BASE/'experiments'
MANIFEST = HERE/'confirm282.json'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def freeze():
    splits = load(RAW/'split_index.json')['splits']
    available = set(splits['validation']) - set(splits['train'])
    for path in [HERE/'validation180.json',HERE/'recovery120.json',*[
            MINI/f'data/{name}.json' for name in ('train8','dev48','test96','demo')]]:
        available.difference_update(row['source'] for row in load(path))
    assert len(available)==94
    ordered = sorted(available,key=lambda sid:sha256(f'confirm20261214:{sid}'.encode()).digest())
    specs = [dict(source=sid,grid=grid,split='validation') for grid in (4,8,16) for sid in ordered]
    if MANIFEST.exists():
        saved = load(MANIFEST)
        assert [{k:v[k] for k in ('source','grid','split')} for v in saved]==specs
        specs = saved
    else:
        MANIFEST.write_text(json.dumps(specs,indent=2))
    with ThreadPoolExecutor(max_workers=5) as pool:
        pinned = list(pool.map(fetch,specs))
    MANIFEST.write_text(json.dumps(pinned,indent=2))
    print('frozen',len(pinned),flush=True)


def run():
    from compare import (torch, cv2, JigsawNetwork, digest, save, extract_layout, static_search,
                         cost_tensor, deliberate, evaluate, METHODS)
    from autojigsaw.data_stream import ExtractionError
    from reobserve import infer
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(41017)
    root = HERE/'results/confirmation'
    root.mkdir(exist_ok=True)
    config = load(HERE/'results/reobserve/settings.json')
    assert config['driver']==digest(HERE/'reobserve.py')
    assert config['previous']['controller']==digest(HERE/'reason.py')
    assert config['previous']['driver']==digest(HERE/'compare.py')
    checkpoint = MINI/'weights/chosen.pt'
    assert config['previous']['checkpoint']==digest(checkpoint)
    settings = dict(model=config,manifest=digest(MANIFEST),driver=digest(Path(__file__)),
                    primary='16x16 exact reobserve vs gate, paired two-sided exact McNemar',
                    secondary='4x4, 8x8, position, route, latency and ablations exploratory')
    if (root/'settings.json').exists():
        assert load(root/'settings.json')==settings
    save(root/'settings.json',settings)
    model = JigsawNetwork()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['network_state'])
    model.eval()
    METHODS[:] = ['gate','quick','controller','reobserve']
    with torch.inference_mode():
        for index,spec in enumerate(load(MANIFEST)):
            grid,source = spec['grid'],spec['source']
            folder = RAW/f'validation/grid_{grid}x{grid}'/source
            path = folder/'layout.png'
            target = root/f'validation-{grid}-{source}.json'
            if target.exists():
                row = load(target)
                if 'scores' in row:
                    continue
            else:
                assert digest(path)==spec['layout_sha256']
                row = dict(spec=spec,predictions={},seconds={})
                pred,secs = row['predictions'],row['seconds']
                start = time.perf_counter()
                try:
                    features,geom = extract_layout(path,grid)
                    values = -model.score_static(features).scores['gate'].numpy()
                except ExtractionError as error:
                    secs.update(shared=time.perf_counter()-start,gate=0.,controller=0.)
                    row['trace'] = dict(actions=['error'],error=str(error))
                    for name in ('gate','quick','controller'):
                        pred[name] = dict(status='extraction_failed',pieces=[])
                else:
                    secs['shared'] = time.perf_counter()-start
                    operations = ['gate','controller'] if index%2==0 else ['controller','gate']
                    for method in operations:
                        start = time.perf_counter()
                        try:
                            if method=='gate':
                                pred['gate'] = static_search(geom,values)[0]
                            else:
                                table = cost_tensor(geom['identities'],values,grid**2)
                                pred['quick'],pred['controller'],row['trace'] = deliberate(geom,values,table)
                        except (ValueError,RuntimeError,IndexError,KeyError) as error:
                            pred[method] = dict(status='solve_failed',pieces=[],error=str(error))
                            if method=='controller':
                                pred['quick'] = pred[method]
                                row['trace'] = dict(actions=['error'],error=str(error))
                        secs[method] = time.perf_counter()-start
                for name,answer in pred.items():
                    pieces = answer['pieces']
                    if pieces:
                        r = min(p['row'] for p in pieces)
                        c = min(p['col'] for p in pieces)
                        pieces = [dict(p,row=int(p['row']-r),col=int(p['col']-c)) for p in pieces]
                    pred[name] = dict(status=answer['status'],pieces=pieces,error=answer.get('error'))
                revision = infer(model,path,grid,row)
                pred['reobserve'] = revision.pop('prediction')
                row['revision'] = revision
                secs['reobserve'] = secs['controller']+revision['extra_seconds']
                save(target,row)
            row['scores'] = evaluate(spec,folder,row)
            save(target,row)
            print(index+1,grid,source,[r['hits'] for r in row['scores'].values()],flush=True)


if __name__=='__main__':
    if '--fetch' in sys.argv:
        freeze()
    else:
        run()
