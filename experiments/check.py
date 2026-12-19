"""Independently rescore every saved neural prediction and check source isolation."""
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE/'results'
BASE = HERE.parent/'baseline-local'
RAW = BASE/'data/raw/JigShape'
MINI = HERE.parent/'AutoJigsaw-mini'


def read(path):
    return json.loads(path.read_bytes())


def key(spec):
    return spec['split'],spec['grid'],spec['source']


def verify(pred,truth,grid):
    if isinstance(pred,list):
        pred = dict(status='ok',pieces=pred)
    pieces = pred['pieces']
    coords = [(item['row'],item['col']) for item in pieces]
    ids = [item['piece_id'] for item in pieces]
    assert all(item.get('rotation_quarters') in (0,None) for item in pieces)
    assert all(type(x)==int for pair in coords for x in pair)
    cnt,positions = Counter(ids),Counter(coords)
    valid = len(ids)==grid**2 and set(ids)==set(truth) and len(positions)==grid**2 and all(
        0<=v<grid for xy in coords for v in xy)
    hits = sum(cnt[ident]==positions[xy]==1 and list(xy)==truth.get(ident)
               for ident,xy in zip(ids,coords)) if pred['status']=='ok' else 0
    return dict(hits=hits,valid=valid,em=valid and hits==grid**2)


def main():
    seen = {r['source'] for n in ('train8','dev48','test96','demo') for r in read(MINI/f'data/{n}.json')}
    split = read(RAW/'split_index.json')['splits']
    known = set(split['train']) | seen
    manifests = []
    for name,grids,size in [('validation180',(4,8,16),60),('recovery120',(8,16),60),('confirm282',(4,8,16),94)]:
        rows = read(HERE/f'{name}.json')
        sources = {r['source'] for r in rows}
        assert len(sources)==size and not known.intersection(sources) and sources<=set(split['validation'])
        known.update(sources)
        manifest = {key(r):r for r in rows}
        assert len(rows)==len(manifest) and set(manifest)=={('validation',g,s) for g in grids for s in sources}
        manifests.append(manifest)
    dev,repair,confirm = manifests
    full = dev.copy()
    for grid in (4,8,16):
        config = read(BASE/f'configs/jigshape_train500_grid{grid}_frame_v1.json')
        files = {r['path']:r for r in config['files']}
        assert len(set(config['sample_ids']))==500
        for source in config['sample_ids']:
            base = f'train/grid_{grid}x{grid}/{source}'
            full['train',grid,source] = dict(source=source,grid=grid,split='train',
                layout_sha256=files[base+'/layout.png']['sha256'],truth_blob=files[base+'/ground_truth.json']['git_blob_sha1'])
    results = {}
    for folder,expected in [('comparison',full),('reobserve',full),('confirmation',confirm),
                            ('recovery',{k:v for k,v in dev.items() if k[1]>4}),('recovery-new',repair)]:
        checked = set()
        predictions = skips = 0
        for path in (OUT/folder).glob('*.json'):
            if path.name=='settings.json':
                continue
            row = read(path)
            if 'scores' not in row and 'skip' not in row:
                continue
            spec = row['spec']
            k = key(spec)
            assert k not in checked and spec==expected[k],path
            checked.add(k)
            if 'skip' in row:
                skips += 1
                continue
            part,g,s = k
            raw = (RAW/part/f'grid_{g}x{g}'/s/'ground_truth.json').read_bytes()
            if part=='train':
                assert hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==spec['truth_blob']
            else:
                assert hashlib.sha256(raw).hexdigest()==spec['ground_truth_sha256']
            truth = json.loads(raw)['id_to_position']
            assert len(truth)==g*g and len(set(map(tuple,truth.values())))==g*g
            answers = row['predictions'] if 'predictions' in row else {'reobserve':row['prediction']}
            assert set(answers)==set(row['scores']) and len(answers)==dict(comparison=7,reobserve=1,confirmation=4).get(folder,6)
            for method,pred in answers.items():
                score = verify(pred,truth,g)
                assert all(score[field]==value for field,value in row['scores'][method].items()),(path,method)
                predictions += 1
        results[folder] = dict(checked=len(checked),planned=len(expected),predictions=predictions,skips=skips)
    report = dict(updated=datetime.now().isoformat(timespec='seconds'),source_separation=True,sets=results,
                  complete=all(s['checked']==s['planned'] for s in results.values()))
    tmp = OUT/'checked.part'
    tmp.write_text(json.dumps(report,indent=2))
    tmp.replace(OUT/'checked.json')
    print(report,flush=True)
    return report


if __name__=='__main__':
    main()
