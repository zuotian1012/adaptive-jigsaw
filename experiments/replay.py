"""Run the pinned baseline in size order with the upstream audit and checkpoints."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from adaptive_jigsaw.batch import run_batch
from adaptive_jigsaw.data.sample_download import ROOT
from adaptive_jigsaw.evaluation.batch_report import audit_batch
from adaptive_jigsaw.large_batch import atomic_json, run_large

OUT = ROOT.parent / 'experiments' / 'results'
RAW = ROOT / 'data/raw/JigShape'
CONFIG = ROOT / 'configs'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def replay():
    os.chdir(ROOT)
    OUT.mkdir(exist_ok=True)
    state_path = OUT / 'baseline.json'
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    state = read(state_path) if state_path.exists() else dict(commit=revision, grids={})
    if state['commit'] != revision:
        raise ValueError('Baseline revision changed')
    state.update(pid=os.getpid(), python=sys.version, status='running')
    if 'error' in state:
        state.setdefault('previous_errors', []).append(state.pop('error'))
    atomic_json(state_path, state)
    try:
        if 'smoke' not in state:
            small = run_batch(CONFIG/'jigshape_train8_frame_v1.json', CONFIG/'jigshape_train8_regions', RAW)
            summary = read(small/'summary.json')
            if summary['exact_position_matches'] != 8:
                raise RuntimeError(f'Check smoke run {small}: {summary}')
            state['smoke'] = str(small)
            atomic_json(state_path, state)
        for grid, workers in [(4, 3), (8, 2), (16, 1)]:
            batch = state['grids'].setdefault(str(grid), dict(workers=workers))
            if batch.get('audited'):
                continue
            def started(path):
                batch['directory'] = str(path)
                atomic_json(state_path, state)
            manifest = CONFIG/f'jigshape_train500_grid{grid}_frame_v1.json'
            regions = CONFIG/('jigshape_train500_seed20261031_regions' if grid == 4 else f'jigshape_train500_grid{grid}_seed20261031_regions')
            resumed = Path(batch['directory']) if 'directory' in batch else None
            if resumed and read(resumed/'checkpoint.json')['status'] == 'complete':
                run = resumed
            else:
                run = run_large(manifest, regions, RAW, workers, resume=resumed, on_started=started)
            audit_batch(run)
            reference = read(ROOT/f'docs/results/mask-frame-v1/{grid}x{grid}/per_sample.json')['samples']
            prior = {row['sample_id']: row for row in reference}
            current = read(run/'per_sample.json')['samples']
            fields = ('status','correct_positions','correct_directed_adjacencies','exact_positions','valid_layout')
            changes = {}
            for row in current:
                key = row['sample_id']
                diff = {field: [prior[key][field],row[field]] for field in fields if prior[key][field] != row[field]}
                if diff:
                    changes[key] = diff
            batch.update(summary=read(run/'summary.json'), audited=read(run/'verification.json')['audit_passed'], changes=changes)
            atomic_json(state_path, state)
        state['status'] = 'complete'
    except Exception as error:
        state['status'] = 'interrupted'
        state['error'] = repr(error)
        raise
    finally:
        state['updated'] = time.time()
        atomic_json(state_path, state)


if __name__ == '__main__':
    replay()
