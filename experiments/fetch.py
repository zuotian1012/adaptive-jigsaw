"""Fetch pinned inputs in parallel and validate every byte against the repository."""
import concurrent.futures
import json
import sys
import threading
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1] / 'baseline-local'
sys.path.insert(0, str(ROOT / 'src'))
from adaptive_jigsaw.data.sample_download import local_path, verify_file

RAW = ROOT / 'data/raw/JigShape'
LOCAL = threading.local()


def fetch(entry):
    target = local_path(RAW, entry['path'])
    if target.exists():
        verify_file(target.read_bytes(), entry)
        return
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = requests.Session()
    for attempt in range(5):
        method = 'resolve' if 'sha256' in entry or attempt % 2 else 'raw'
        url = f"https://huggingface.co/datasets/{manifest['repo_id']}/{method}/{manifest['revision']}/{entry['path']}"
        try:
            response = LOCAL.session.get(url, timeout=(10, 45))
            response.raise_for_status()
            verify_file(response.content, entry)
            target.parent.mkdir(exist_ok=True, parents=True)
            part = target.with_suffix(target.suffix+'.part')
            part.write_bytes(response.content)
            part.rename(target)
            return
        except (requests.RequestException, ValueError) as error:
            if attempt == 4:
                print('pending', entry['path'], str(error).split('?')[0][:150], flush=True)
                return entry
            time.sleep(2**attempt)


if __name__ == '__main__':
    todo = sys.argv[1:] or ['sample', 'train8_frame_v1', 'train500_grid4_frame_v1',
                            'train500_grid8_frame_v1', 'train500_grid16_frame_v1']
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        for name in todo:
            manifest = json.loads((ROOT / f'configs/jigshape_{name}.json').read_text(encoding='utf-8'))
            pending = manifest['files']
            for turn in range(3):
                print(name, 'required', len(pending), flush=True)
                tasks = [pool.submit(fetch, entry) for entry in pending]
                pending = []
                for count, task in enumerate(concurrent.futures.as_completed(tasks), 1):
                    failed = task.result()
                    if failed:
                        pending.append(failed)
                    if count % 50 == 0:
                        print(name, count, 'pending', len(pending), flush=True)
                if not pending:
                    break
            failures.extend(pending)
            print(name, 'remaining', len(pending), flush=True)
    raise SystemExit(bool(failures))
