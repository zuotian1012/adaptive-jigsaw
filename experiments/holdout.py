"""Select new validation IDs by hash before measuring models on them."""
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import requests

BASE = Path(__file__).resolve().parents[1]
MINI = BASE/'AutoJigsaw-mini'
RAW = BASE/'baseline-local/data/raw/JigShape'
REVISION = '636aee0513ce75488f455555d1ad8f595c5c5044'


def fetch(spec):
    grid, source = spec['grid'], spec['source']
    folder = RAW/f'validation/grid_{grid}x{grid}'/source
    folder.mkdir(parents=True, exist_ok=True)
    for name in ('layout.png','ground_truth.json'):
        path = folder/name
        if not path.exists():
            for attempt in range(4):
                method = 'raw' if name.endswith('.json') and attempt % 2 == 0 else 'resolve'
                try:
                    url = f'https://huggingface.co/datasets/ShawnLi02/JigShape-Train/{method}/{REVISION}/{path.relative_to(RAW).as_posix()}'
                    response = requests.get(url,timeout=(10,40))
                    response.raise_for_status()
                    if name.endswith('.json'):
                        data = response.json()
                        assert (data['instance_id'],data['grid_size']) == (source,grid)
                    else:
                        assert response.content.startswith(b'\x89PNG\r\n\x1a\n')
                    path.write_bytes(response.content)
                    break
                except requests.RequestException:
                    if attempt == 3:
                        raise
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        field = name.split('.')[0]+'_sha256'
        if field in spec and digest != spec[field]:
            raise ValueError(path)
        spec[field] = digest
    return spec


if __name__ == '__main__':
    seen = {row['source'] for name in ['train8','dev48','test96','demo']
            for row in json.loads((MINI/f'data/{name}.json').read_text())}
    splits = json.loads((RAW/'split_index.json').read_text())['splits']
    available = set(splits['validation']) - seen - set(splits['train'])
    ids = sorted(available, key=lambda sid: hashlib.sha256(f'20261214:{sid}'.encode()).digest())[:60]
    assert len(ids) == 60
    path = Path(__file__).with_name('validation180.json')
    specs = [dict(source=sid,grid=grid,split='validation') for sid in ids for grid in (4,8,16)]
    if path.exists():
        pinned = json.loads(path.read_text())
        assert [{key:row[key] for key in ('source','grid','split')} for row in pinned] == specs
        specs = pinned
    path.write_text(json.dumps(specs,indent=2))
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(fetch,specs))
    path.write_text(json.dumps(rows,indent=2))
    print('validation',len(rows))
