"""Frozen Zolver test manifest and disjoint training inputs for a new model."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import hashlib
import json
import threading
import time
import requests
import sys
from io import BytesIO
from exclude_overlap import HERE,BASE,RAW,MINI,REV,GRIDS,read,digest,require,write,official,sources,training_pool

ROOT = HERE/'separated'
TRAIN = '7764662b36e390aa13735e81e0191f8320e49724a7ef469eb4d0bc8157028fd6'
TEST = '9a88f48efd721823bbd47b0d4d74fce06867a141bc7489becfd0d4484fb5ea1d'
LOCAL = threading.local()


def freeze():
    train,test = read(ROOT/'train.json'),read(ROOT/'test.json')
    require(digest(ROOT/'train.json')==TRAIN and digest(ROOT/'test.json')==TEST,'Manifest changed')
    original = training_pool()
    require([{k:r[k] for k in ('source','grid','split','layout_sha256')} for r in test]==original,'Zolver mismatch')
    eligible = official()['train']-sources(test)
    require(len(eligible)==22492 and len(train)==89968 and len(test)==1500,'Incorrect split counts')
    require({(r['source'],r['grid']) for r in train}=={(s,g) for s in eligible for g in GRIDS}
            and all(r['split']=='train' for r in train),'Train/test leakage or incomplete coverage')
    return train,test


def folder(spec):
    g = spec['grid']
    return RAW/'train'/f'grid_{g}x{g}'/spec['source']


def check_test(spec):
    path = folder(spec)
    truth = (path/'ground_truth.json').read_bytes()
    require(hashlib.sha1(f'blob {len(truth)}\0'.encode()+truth).hexdigest()==spec['truth_blob'],path)
    require(digest(path/'layout.png')==spec['layout_sha256'],path)


def request(spec,name):
    if not hasattr(LOCAL,'session'):
        LOCAL.session = requests.Session()
    g,s = spec['grid'],spec['source']
    for attempt in range(10):
        mode = 'raw' if name.endswith('json') and attempt%2==0 else 'resolve'
        url = f'https://huggingface.co/datasets/ShawnLi02/JigShape-Train/{mode}/{REV}/train/grid_{g}x{g}/{s}/{name}'
        try:
            resp = LOCAL.session.get(url,timeout=(10,30),params={'download':'true'} if attempt%2 else None)
            resp.raise_for_status()
            data = resp.content
            if name.endswith('png'):
                if not (data.startswith(b'\x89PNG') and data[-8:-4]==b'IEND'):
                    # A truncated object at the pinned revision cannot be repaired by retrying.
                    # Never accept an incomplete transfer as a source failure.
                    actual = sha256(data).hexdigest()
                    require(any(h.headers.get('X-Linked-Etag','').strip('"')==actual and
                                h.headers.get('X-Linked-Size')==str(len(data)) for h in resp.history),
                            'Incomplete transfer')
                    write(ROOT/'source_errors'/f'{g}-{s}.json',dict(**spec,revision=REV,sha256=actual,
                          size=len(data),reason='Incomplete PNG at pinned repository revision'))
            else:
                obj = json.loads(data)
                require((obj['instance_id'],obj['grid_size'])==(s,g),'Training target mismatch')
            return data
        except (requests.RequestException,ValueError,KeyError) as err:
            if attempt==9:
                raise RuntimeError(f'Download failed for {s} grid {g}, {name}') from err
            LOCAL.session.close()
            LOCAL.session = requests.Session()
            time.sleep(min(2**attempt,15))


def fetch(spec):
    g,s = spec['grid'],spec['source']
    cached = ROOT/'warmup'/f'{g}-{s}'
    if (cached/'saved.json').exists():
        hashes = read(cached/'saved.json')
        data = tuple((cached/name).read_bytes() for name in ('layout.png','ground_truth.json'))
        require([sha256(x).hexdigest() for x in data]==hashes,'Warmup input changed')
        return data
    return request(spec,'layout.png'),request(spec,'ground_truth.json')


def cache(spec):
    raw = fetch(spec)
    path = ROOT/'warmup'/f"{spec['grid']}-{spec['source']}"
    path.mkdir(exist_ok=True,parents=True)
    for name,content in zip(('layout.png','ground_truth.json'),raw):
        (path/name).write_bytes(content)
    write(path/'saved.json',[sha256(x).hexdigest() for x in raw])


def observation(spec):
    sys.path[:0] = [p for p in (str(MINI),str(MINI/'src')) if p not in sys.path]
    import cv2
    from autojigsaw.data_stream import extract_layout,_positions,ExtractionError
    cv2.setNumThreads(1)
    image,target = fetch(spec)
    positions = _positions(target,spec)
    record = dict(**spec,layout_sha256=sha256(image).hexdigest(),target_sha256=sha256(target).hexdigest())
    if not (image.startswith(b'\x89PNG') and image[-8:-4]==b'IEND'):
        evidence = read(ROOT/'source_errors'/f"{spec['grid']}-{spec['source']}.json")
        require(evidence['sha256']==record['layout_sha256'] and evidence['revision']==REV and
                evidence['size']==len(image),'Unconfirmed invalid input')
        return None,dict(record,extraction_error=evidence['reason'])
    try:
        sample,_ = extract_layout(BytesIO(image),spec['grid'])
    except ExtractionError as err:
        return None,dict(record,extraction_error=str(err))
    sample['positions'] = positions
    return sample,record


if __name__=='__main__':
    train,test = freeze()
    with ThreadPoolExecutor(max_workers=8) as pool:
        tasks = [pool.submit(cache,r) for r in train[:128]]
        for spec in test:
            check_test(spec)
        print('Verified 1500 Zolver layouts and targets',flush=True)
        for i,future in enumerate(tasks,1):
            future.result()
            if i%8==0:
                print('warmup',i,flush=True)
    write(ROOT/'verified.json',dict(train=TRAIN,test=TEST,revision=REV,train_sources=22492,test_sources=500,
         shared_sources=0,train_count=89968,test_count=1500,verified_layouts=1500,verified_targets=1500))
