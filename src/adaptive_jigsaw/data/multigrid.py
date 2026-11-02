"""Prepare 8x8/16x16 inputs for the frozen 500-ID training cohort."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import json
import time
import threading
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
from PIL import Image

from .prepare import canonical, read_json, sha256
from .sample_download import ROOT, download, local_path
from .scale import save_immutable


def regions_from_layout(path: Path, puzzle_id: str, grid: int, templates: dict) -> dict:
    layout = templates['layouts'][str(grid)]
    pitch = layout['pitch']
    with Image.open(path) as im:
        if im.mode != 'RGB' or list(im.size) != layout['image_size_wh']:
            raise ValueError('Unsupported layout size or mode')
        rgb = np.array(im)
    regions = []
    for row in range(grid):
        for col in range(grid):
            crop = rgb[pitch-5+row*pitch:pitch+6+row*pitch,
                       pitch//2-18+col*pitch:pitch//2+20+col*pitch]
            digest = hashlib.sha256(crop.tobytes()).hexdigest()
            if digest not in templates['glyph_sha256_to_id']:
                raise ValueError(f'Unrecognized visible label at ({row}, {col})')
            regions.append({'piece_id': templates['glyph_sha256_to_id'][digest],
                            'roi_xyxy': [5+col*pitch,5+row*pitch,pitch-5+col*pitch,pitch-5+row*pitch]})
    if {r['piece_id'] for r in regions} != {str(i) for i in range(grid*grid)}:
        raise ValueError('Missing, duplicate or out-of-range visible IDs')
    return {'schema_version':1, 'puzzle_id':puzzle_id, 'input_path':puzzle_id+'/layout.png',
            'input_sha256':sha256(path), 'image_size_wh':layout['image_size_wh'],
            'background_rgb':[240,240,240], 'minimum_piece_area':1000,
            'identity_source':{'type':'exact_visible_label_template_verification',
                               'version':templates['version'], 'reference_sha256':templates['reference_sha256'],
                               'ground_truth_used':False, 'region_basis':'Fixed rendering slots; ID from matched visible glyph only.'},
            'regions':regions}


def build(grid: int, workers: int = 8) -> Path:
    if grid not in (8,16) or not 1 <= workers <= 16:
        raise ValueError('Expected grid 8 or 16 and 1..16 download workers')
    base = read_json(ROOT/'configs/jigshape_train500_seed20261031.json')
    raw = ROOT/'data/raw/JigShape'
    if sha256(raw/'split_index.json') != base['split_index_sha256']:
        raise ValueError('Official split index changed')
    selected = base['sample_ids']
    stem = f'jigshape_train500_grid{grid}_seed20261031'
    cache = ROOT/'data/manifests'/stem
    cache.mkdir(parents=True,exist_ok=True)
    templates = read_json(ROOT/'configs/jigshape_multigrid_label_templates.json')
    if not local_path(raw,templates['reference_input']).exists():
        download(read_json(ROOT/'configs/jigshape_multigrid_reference.json'),raw)
    if sha256(local_path(raw,templates['reference_input'])) != templates['reference_sha256']:
        raise ValueError('Visually verified label reference changed')

    request_lock=threading.Lock()
    last_request=[0.0]
    def metadata(sid):
        target=local_path(cache,sid+'.json')
        if target.exists():
            return read_json(target)['files']
        prefix=f'train/grid_{grid}x{grid}/{sid}'
        url=f"https://huggingface.co/api/datasets/{base['repo_id']}/tree/{base['revision']}/{prefix}"
        for attempt in range(8):
            try:
                with request_lock:
                    time.sleep(max(0,1.1-(time.monotonic()-last_request[0])))
                    last_request[0]=time.monotonic()
                with urlopen(url,timeout=45) as response:
                    items=json.load(response)
                files=[{'path':f['path'],'size':f['size'],
                        **({'sha256':f['lfs']['oid']} if 'lfs' in f else {'git_blob_sha1':f['oid']})}
                       for f in items if Path(f['path']).name in ('layout.png','ground_truth.json')]
                if {f['path'] for f in files}!={prefix+'/'+name for name in ('layout.png','ground_truth.json')}:
                    raise ValueError('Unexpected pinned dataset files')
                save_immutable(target,{'files':files})
                return files
            except OSError as error:
                if attempt==7: raise
                delay=min(60,5*2**attempt)
                if isinstance(error,HTTPError) and error.code==429:
                    retry=error.headers.get('Retry-After','')
                    if retry.isdecimal(): delay=max(delay,int(retry))
                    print(f'grid {grid}: rate limited; respecting {delay}s backoff',flush=True)
                time.sleep(delay)

    found={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(metadata,sid):sid for sid in selected}
        for future in as_completed(pending):
            found[pending[future]]=future.result()
            if len(found)%25==0: print(f'grid {grid}: metadata {len(found)}/500',flush=True)
    manifest={k:base[k] for k in ('schema_version','repo_id','revision','license','sample_ids','seed',
                                 'excluded_prior_development_ids','split_index_sha256','split','selection')}
    manifest.update(batch_id=stem,grid_size=grid,download_source=False,protocol='large-train-multigrid-v1',
                    cohort_note='Same frozen IDs as 4x4; cross-grid image content is not guaranteed identical by this dataset.',
                    solver={'no_rotation':True,'alignment':'mask-grid-v2','timeout_seconds':600,'extract_workers':2,'compact_pixels':True},
                    files=[f for sid in selected for f in found[sid]])
    manifest_path=ROOT/'configs'/(stem+'.json')
    save_immutable(manifest_path,manifest)
    print(f"Frozen grid {grid}: {sum(f['size'] for f in manifest['files'])} bytes",flush=True)
    regions_dir=ROOT/'configs'/(stem+'_regions')
    regions_dir.mkdir(exist_ok=True)
    def fetch(sid):
        receipt=download({**manifest,'files':found[sid]},raw)
        puzzle_id=f'train/grid_{grid}x{grid}/{sid}'
        try:
            config=regions_from_layout(local_path(raw,puzzle_id+'/layout.png'),puzzle_id,grid,templates)
            save_immutable(regions_dir/(sid+'.json'),config)
            return {'sample_id':sid,'regions_ready':True,'download':receipt}
        except ValueError as error:
            return {'sample_id':sid,'regions_ready':False,'error':str(error),'download':receipt}
    receipts=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending=[pool.submit(fetch,sid) for sid in selected]
        for future in as_completed(pending):
            receipts.append(future.result())
            if len(receipts)%10==0: print(f'grid {grid}: download/labels {len(receipts)}/500',flush=True)
    (cache/'preparation_receipt.json').write_text(canonical({'samples':receipts}),encoding='utf-8')
    print(str(manifest_path),flush=True)
    return manifest_path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid',type=int,choices=(8,16),required=True)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    build(args.grid,args.workers)
