"""Resource preflight only. Never imported by the 500-case batch."""
from pathlib import Path
import os
from datetime import datetime
from adaptive_jigsaw.batch import run_one
from adaptive_jigsaw.data.prepare import read_json
from adaptive_jigsaw.data.sample_download import ROOT

os.chdir(ROOT)
out = ROOT.parent/'experiments/results'/datetime.now().strftime('preflight-%Y%m%d-%H%M%S')
for grid in (8,16):
    manifest = read_json(ROOT/f'configs/jigshape_train500_grid{grid}_frame_v1.json')
    regions = ROOT/f'configs/jigshape_train500_grid{grid}_seed20261031_regions'
    source = manifest['sample_ids'][0]
    print('starting',grid,source,flush=True)
    row = run_one(source,manifest,regions,ROOT/'data/raw/JigShape',out/str(grid))
    released = read_json(ROOT/f'docs/results/mask-frame-v1/{grid}x{grid}/per_sample.json')['samples']
    expected = next(sample for sample in released if sample['sample_id']==source)
    print(grid,source,row['status'],row['metrics']['strict']['correct_positions'],row['sample_total_seconds'],
          'reference',expected['status'],expected['correct_positions'],flush=True)
