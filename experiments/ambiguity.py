"""Explain strict failures with byte-identical physical tiles, excluding printed IDs."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE/'results'
RAW = HERE.parent/'baseline-local/data/raw/JigShape'


def read(path):
    return json.loads(path.read_bytes())


def inspect(row):
    spec = row['spec']
    grid,source,split = spec['grid'],spec['source'],spec['split']
    folder = RAW/split/f'grid_{grid}x{grid}'/source
    truth = read(folder/'ground_truth.json')['id_to_position']
    by_cell = {tuple(rc):key for key,rc in truth.items()}
    answer = row['prediction'] if 'prediction' in row else row['predictions']['reobserve']
    with Image.open(folder/'layout.png') as image:
        step = (image.width-12)//grid
        assert image.size==(step*grid+12,step*grid+32)
        fingerprints = {}
        for i in range(grid*grid):
            r,c = divmod(i,grid)
            tile = image.crop((c*step+6,r*step+6,(c+1)*step-6,(r+1)*step-6))
            fingerprints[str(i)] = hashlib.sha256(tile.tobytes()).hexdigest()
    misplaced = [(p['piece_id'],by_cell.get((p['row'],p['col']))) for p in answer['pieces']
                 if [p['row'],p['col']]!=truth[p['piece_id']]]
    same = [(a,b) for a,b in misplaced if b is not None and fingerprints[a]==fingerprints[b]]
    valid = row['scores']['reobserve']['valid'] and answer['status']=='ok'
    groups = Counter(fingerprints.values())
    return dict(source=source,valid=valid,identical_pairs=same,wrong=grid**2-row['scores']['reobserve']['hits'],
                ambiguous_groups=sum(count>1 for count in groups.values()),
                only_indistinguishable=bool(valid and same and len(same)==len(misplaced)))


def scan(cache):
    lines = ['# 严格计分下的错题分析','','只分析复核加重看后未拼对的题。去掉编号与间隔，保留完整的凹凸边缘、背景与 RGB 像素，逐块比较预测位置的碎片与标准碎片。两块的像素完全相同时，交换身份仍会被严格指标判错。所有原分数照常保留。','',
             '| 清单 | 尺寸 | 已跑 | 严格错题 | 非完整有效解 | 所有错位均为相同像素互换 |','|---|---|---:|---:|---:|---:|']
    counts = Counter()
    failures = defaultdict(list)
    for folder in ('reobserve','confirmation'):
        for path in (OUT/folder).glob('*-*.json'):
            if path not in cache:
                row = read(path)
                if 'scores' not in row:
                    continue
                spec = row['spec']
                group = ('另留验证' if folder=='confirmation' else '固定训练' if spec['split']=='train' else '开发验证',spec['grid'])
                cache[path] = group,None if row['scores']['reobserve']['em'] else inspect(row)
            group,error = cache[path]
            counts[group] += 1
            if error:
                failures[group].append(error)
    for (label,grid),n in sorted(counts.items()):
        errors = failures[label,grid]
        lines.append(f"| {label} | {grid}×{grid} | {n} | {len(errors)} | {sum(not r['valid'] for r in errors)} | {sum(r['only_indistinguishable'] for r in errors)} |")
    lines.extend(['','裁剪按 JigShape 当前版式，每个方格去掉四边各 6 像素的留白与编号区域。按原始像素的 SHA-256 判断相同，未放宽颜色或形状阈值。这项分析使用答案，只在求解结束后运行。','',
        '| 清单 | 尺寸 | 来源 | 错位数 | 其中像素相同 | 仅像素相同互换 |','|---|---|---|---:|---:|---|'])
    for (label,grid),errors in sorted(failures.items()):
        for error in sorted(errors,key=lambda r:r['source']):
            lines.append(f"| {label} | {grid}×{grid} | `{error['source']}` | {error['wrong']} | {len(error['identical_pairs'])} | {'是' if error['only_indistinguishable'] else '否'} |")
    tmp = OUT/'ambiguity.part'
    tmp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    tmp.replace(OUT/'ambiguity.md')
    return sum(counts.values())


if __name__=='__main__':
    cache = {}
    previous = -1
    while True:
        total = scan(cache)
        if total!=previous:
            last_change = time.monotonic()
            previous = total
            print(total,flush=True)
        if total==1962 or '--follow' not in sys.argv:
            break
        if time.monotonic()-last_change>3600:
            raise TimeoutError('No additional predictions in one hour')
        time.sleep(120)
