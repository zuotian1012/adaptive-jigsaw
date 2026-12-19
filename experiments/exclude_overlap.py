"""Filter JigShape manifests by source before scoring. Keep reproduction inputs intact."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'baseline-local'
MINI = HERE.parent/'AutoJigsaw-mini'
RAW = BASE/'data/raw/JigShape'
OUTPUT = HERE/'results/isolation'
REV = '636aee0513ce75488f455555d1ad8f595c5c5044'
INDEX_SHA = 'da5f493ced151aba6d056fe489f3eaf2d3627ae08027a85a582a99c853387d33'
GRIDS = (4,8,12,16)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.part')
    text = obj if isinstance(obj,str) else json.dumps(obj,indent=2,ensure_ascii=False)
    tmp.write_bytes(text.encode('utf-8'))
    tmp.replace(path)


def require(condition,message):
    if not condition:
        raise ValueError(message)


def official():
    path = RAW/'split_index.json'
    require(digest(path)==INDEX_SHA,'Unexpected official split index')
    groups = read(path)['splits']
    splits = {k:set(v) for k,v in groups.items()}
    require(len(set.union(*splits.values()))==sum(map(len,groups.values())),
            'Duplicate source within or across official splits')
    return splits


def manifest(path):
    obj = read(path)
    if isinstance(obj,dict) and 'sample_ids' in obj:
        require(obj['revision']==REV and obj['split_index_sha256']==INDEX_SHA,'Different data revision')
        hashes = {f['path']:f.get('sha256') for f in obj['files']}
        split,g = obj['split'],obj['grid_size']
        return [dict(split=split,source=s,grid=g,layout_sha256=hashes[f'{split}/grid_{g}x{g}/{s}/layout.png'])
                for s in obj['sample_ids']]
    if isinstance(obj,dict):
        obj = obj['samples']
    require(isinstance(obj,list),'Expected a JSON list of JigShape instances')
    return obj


def sources(rows):
    return {r['source'] for r in rows}


def training_pool():
    runs = {}
    for g in (4,8,16):
        rows = manifest(BASE/f'configs/jigshape_train500_grid{g}_frame_v1.json')
        require(len(rows)==len(sources(rows))==500 and all(r['split']=='train' and r['grid']==g for r in rows),
                'Unexpected baseline manifest')
        runs[g] = rows
    require(sources(runs[4])==sources(runs[8])==sources(runs[16]),'Baseline IDs differ by grid')
    return sum(runs.values(),[])


def filter_rows(rows,splits,blocked=(),train_hashes=()):
    """Reject the whole source for train membership, a prior role or a copied layout."""
    rejected = defaultdict(set)
    seen = set()
    for r in rows:
        s,g,part = r['source'],r['grid'],r['split']
        require(isinstance(s,str) and s and type(g)==int and g in GRIDS,'Invalid ID or grid')
        if s in splits['train']:
            rejected[s].add('official_train')
        if s in blocked:
            rejected[s].add('previous_use')
        if part not in ('validation','test','train') or s not in splits.get(part,()):
            rejected[s].add('unknown_or_wrong_split')
        if r.get('layout_sha256') in train_hashes:
            rejected[s].add('same_training_layout')
    kept,removed = [],[]
    for r in rows:
        key = r['source'],r['grid']
        reasons = sorted(rejected.get(key[0],()))
        if not reasons and key in seen:
            reasons = ['duplicate_instance']
        if reasons:
            removed.append(dict(**r,excluded_for=reasons))
        else:
            kept.append(r)
        seen.add(key)
    return kept,removed


def cohorts():
    groups = {name:manifest(MINI/f'data/{name}.json') for name in ('train8','dev48','demo','test96')}
    groups.update({name:manifest(HERE/f'{name}.json') for name in ('validation180','recovery120','confirm282')})
    return groups


def primary(groups,splits,pool):
    prior = set().union(*(sources(rows) for key,rows in groups.items() if key!='confirm282'))
    hashes = {r['layout_sha256'] for r in pool}
    for rows in groups.values():
        hashes.update(r['layout_sha256'] for r in rows if r['source'] in splits['train'] and r.get('layout_sha256'))
    kept,removed = filter_rows(groups['confirm282'],splits,prior,hashes)
    return kept,removed


def checked_confirmation():
    settings = read(HERE/'results/confirmation/settings.json')
    require(digest(HERE/'confirm282.json')==settings['manifest'],'Frozen evaluation inputs changed')
    require(digest(MINI/'weights/chosen.pt')==settings['model']['previous']['checkpoint'],'Wrong model')
    kept,removed = primary(cohorts(),official(),training_pool())
    require(not removed and len(kept)==282 and len(sources(kept))==94 and
            all(r['split']=='validation' and r['grid'] in (4,8,16) for r in kept),
            'Evaluation contamination or incomplete cohort. Run exclude_overlap.py and inspect exclusions.')
    return kept


def audit():
    splits,groups,pool = official(),cohorts(),training_pool()
    ids = sources(pool)
    require(ids<=splits['train'],'Unexpected official split for baseline')
    clean,dropped = primary(groups,splits,pool)
    old,old_removed = filter_rows(pool,splits)
    require(not old and len(old_removed)==1500,'Baseline must be excluded in full')
    write(OUTPUT/'excluded_baseline.json',old_removed)
    write(OUTPUT/'validation_clean.json',clean)
    write(OUTPUT/'excluded_validation.json',dropped)
    remaining = sorted(splits['train']-ids)
    retrain = [dict(source=s,grid=g,split='train') for s in remaining for g in GRIDS]
    write(OUTPUT/'retrain_without_500.json',retrain)
    results = {}
    for name,rows in {'baseline':pool,**groups}.items():
        kept,removed = filter_rows(rows,splits)
        results[name] = dict(instances=len(rows),sources=len(sources(rows)),
            train_sources=len(sources(rows)&splits['train']),train_instances=sum(r['source'] in splits['train'] for r in rows),
            eligible_after_train_filter=len(kept),reasons=dict(Counter(v for r in removed for v in r['excluded_for'])))
    pairs = {f'{a}/{b}':sorted(sources(groups[a])&sources(groups[b]))
             for i,a in enumerate(groups) for b in list(groups)[i+1:] if sources(groups[a])&sources(groups[b])}
    summary = dict(revision=REV,index_sha256=INDEX_SHA,official={k:len(v) for k,v in splits.items()},
                   cohorts=results,shared_sources=pairs,primary_kept=len(clean),primary_removed=len(dropped),
                   retrain_sources=len(remaining),retrain_instances=len(retrain))
    write(OUTPUT/'audit.json',summary)
    lines = ['# 训练与评测隔离核查','',
        '按官方源图 ID 跨尺寸排除，数据版本为 `'+REV+'`。官方 train、validation、test 分别含 22,992、250、500 个 ID，三者交集逐对为空。', '',
        '| 清单 | 题数 | 源图数 | 属于训练集的源图 | 属于训练集的题目 | 仅按训练划分过滤后保留 |',
        '|---|---:|---:|---:|---:|---:|']
    for name,r in results.items():
        lines.append(f"| {name} | {r['instances']} | {r['sources']} | {r['train_sources']} | {r['train_instances']} | {r['eligible_after_train_filter']} |")
    lines.extend(['','只保留当前另留验证组用于本次泛化汇总。额外排除已用于开发、演示、历史测试和错位诊断的源图，并比对已知训练布局哈希。', '',
        f'另留验证保留 {len(clean)} 题，排除 {len(dropped)} 题。全部原版 1,500 题保留作复现和训练集诊断，不进入泛化汇总。', '',
        '主训练记录为 91,942 / 91,968。若按历史报告所述每个实例只计一次，1,500 题中至少 1,474 题参与过主训练。权重未提供 26 个例外的逐题名单，所以按官方训练全集排除。', '',
        '同源 ID 会跨尺寸一起剔除。当前审核依据为官方划分和本地清单，不能排除不同 ID 对应近似图片。历史 test96 属于 validation。它的汇总与开发汇总使用同一个总清单指纹，无法单凭该指纹追溯历史预测。', '',
        f'另存从头训练清单，剔除固定 500 个源图的全部四种尺寸，剩余 {len(remaining):,} 个 ID、{len(retrain):,} 题。该清单不会改变已训练的权重。固定 500 题已用于方法开发，新训练也应单列为开发对照。', '',
        '清单间共有 ID 详见 [审计数据](audit.json)。[过滤后另留验证清单](validation_clean.json) · [复现题排除明细](excluded_baseline.json) · [从头训练清单](retrain_without_500.json)'])
    write(OUTPUT/'audit.md','\n'.join(lines)+'\n')
    print(json.dumps(summary,ensure_ascii=False))
    checked_confirmation()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,nargs='+',help='One or more JSON manifests to combine and filter')
    parser.add_argument('--output',type=Path,help='New filtered manifest, with an adjacent exclusions file')
    parser.add_argument('--exclude',type=Path,nargs='+',default=[],help='Also block all source IDs in these lists')
    args = parser.parse_args()
    if not args.input and not args.output and not args.exclude:
        return audit()
    if not args.input or not args.output:
        parser.error('Provide both --input and --output')
    excluded = args.output.with_name(args.output.stem+'.excluded.json')
    require(not args.output.exists() and not excluded.exists() and excluded!=args.output,'Choose a new output file')
    blocked = set().union(*(sources(manifest(p)) for p in args.exclude))
    rows = [row for p in args.input for row in manifest(p)]
    splits = official()
    hashes = {r['layout_sha256'] for r in training_pool()+rows if r['source'] in splits['train'] and r.get('layout_sha256')}
    kept,removed = filter_rows(rows,splits,blocked,hashes)
    write(args.output,kept)
    write(excluded,removed)
    print(f'kept={len(kept)} removed={len(removed)}')
    if not kept:
        raise SystemExit('No eligible evaluation cases remain.')


if __name__=='__main__':
    main()
