"""Summarize local runs. Only matched IDs contribute to paired comparisons."""
import argparse
from collections import Counter
from datetime import datetime
import json
import math
import random
from pathlib import Path
import statistics
import time
from functools import lru_cache
from exclude_overlap import checked_confirmation,require

HERE = Path(__file__).resolve().parent
OUT = HERE/'results'
BASE = HERE.parent/'baseline-local'
NAMES = {'fixed':'CNN 固定融合','sum':'接缝求和','mlp':'局部 MLP','transformer':'局部 Transformer',
         'gate':'CNN 门控全搜索','quick':'门控快速拼接','controller':'选择性复核'}


@lru_cache(maxsize=7500)
def cached(path,modified):
    row = json.loads(path.read_text(encoding='utf-8'))
    return {key:row[key] for key in ('sample_id','status','metrics')}


def read(path):
    if path.parent.name in ('comparison','reobserve','confirmation','recovery','recovery-new'):
        return condensed(path,path.stat().st_mtime_ns)
    if path.name=='record.json':
        return cached(path,path.stat().st_mtime_ns)
    return json.loads(path.read_text(encoding='utf-8'))


@lru_cache(maxsize=5000)
def condensed(path,modified):
    row = json.loads(path.read_text(encoding='utf-8'))
    return {key:value for key,value in row.items() if key not in ('predictions','prediction','zolver_trace')}


def write(path, content):
    temporary = path.with_suffix('.part')
    temporary.write_text(content,encoding='utf-8')
    temporary.replace(path)


def baseline(lines, state):
    lines.extend(['## 原版 Zolver 本机复跑','',
        '抽样种子为 `20261031`。固定朝向，使用 `mask-frame-v1` 和 `mask-grid-v2`。失败与超时计零，非法布局保留位置部分分。', '',
        '| 尺寸 | 本机进度 | 本机位置准确率 | 本机整图正确数 | 发布位置准确率 | 发布整图正确数 | 已跑同题差异数 |',
        '|---|---:|---:|---:|---:|---:|---:|'])
    local = {}
    for grid in (4,8,16):
        item = state['grids'].get(str(grid),{})
        prior = read(BASE/f'docs/results/mask-frame-v1/{grid}x{grid}/per_sample.json')['samples']
        reference = {row['sample_id']:row for row in prior}
        assert len(reference)==len(prior)==500
        published = sum(row['correct_positions'] for row in prior)/(500*grid**2)
        exact = sum(row['exact_positions'] for row in prior)
        records = {}
        if 'directory' in item:
            directory = Path(item['directory'])
            checkpoint = read(directory/'checkpoint.json')
            for entry in checkpoint['completed']:
                row = read(directory/entry['record_path'])
                key = row['sample_id']
                assert key in reference and key not in records
                strict = row['metrics']['strict']
                records[key] = dict(status=row['status'],correct_positions=strict['correct_positions'],
                    exact_positions=strict['exact_match'],valid_layout=strict['valid_layout'],
                    correct_directed_adjacencies=strict['true_positive_directed_adjacencies'])
        local[grid] = records
        count = len(records)
        diff = [key for key,row in records.items() if any(value!=reference[key][name] for name,value in row.items())]
        position = f"{sum(row['correct_positions'] for row in records.values())/(count*grid**2):.4%}" if count else '待运行'
        em = str(sum(row['exact_positions'] for row in records.values())) if count else '—'
        status = '已复核' if item.get('audited') else '未完成'
        lines.append(f'| {grid}×{grid} | {count}/500 {status} | {position} | {em} | {published:.4%} | {exact}/500 | {len(diff) if count else "—"} |')
    lines.extend(['','同题差异逐项比较状态、位置数、有向邻接数、合法性及整图标志。发布列为完整 500 题，未完成组的本机比例只覆盖已记录题。',
                  '',f"仓库提交 `{state['commit']}`。本机使用 Python 3.11.11 和原锁定依赖，仅对中文路径使用 OpenCV 内存编解码。三组依次运行，并行题数为 3、2、1，单题限时为 60、600、600 秒。",''])
    return local


def load_rows(folder):
    rows = {}
    for path in (OUT/folder).glob('*.json'):
        if path.name=='settings.json':
            continue
        row = read(path)
        if 'scores' not in row and 'skip' not in row:
            continue
        spec = row['spec']
        key = (spec['split'],spec['grid'],spec['source'])
        assert key not in rows
        rows[key] = row
    return rows


def count_em(rows, method):
    return sum(row['scores'][method]['em'] for row in rows)


def paired_p(wins, losses):
    count = wins + losses
    return min(1., 2*sum(math.comb(count,index) for index in range(min(wins,losses)+1))/2**count)


def speed_interval(timed):
    pairs = [(row['seconds']['shared']+row['seconds']['gate'],
              row['seconds']['shared']+row['seconds']['controller']) for row in timed]
    generator = random.Random(20261214)
    ratios = []
    for _ in range(2000):
        before, after = zip(*generator.choices(pairs,k=len(pairs)))
        ratios.append(sum(before)/sum(after))
    ratios.sort()
    return ratios[49],ratios[1949]


def compare(lines,rows,local):
    for split, quota, name in [('validation',60,'开发验证集'),('train',500,'训练集诊断（不计入泛化成绩）')]:
        lines += [f'## {name}上的模型对照','',
            '| 方法 | 4×4 整图 / PA | 8×8 整图 / PA | 16×16 整图 / PA |','|---|---:|---:|---:|']
        groups = {grid:[row for (part,size,_),row in rows.items() if part == split and size == grid] for grid in (4,8,16)}
        for method, label in NAMES.items():
            values = []
            for grid, group in groups.items():
                assert len(group)<=quota
                if not group:
                    values.append('待运行')
                    continue
                hits = sum(row['scores'][method]['hits'] for row in group)
                values.append(f'{count_em(group,method)}/{len(group)} · {hits/(grid**2*len(group)):.3%}')
            lines.append('| '+label+' | '+' | '.join(values)+' |')
        lines.extend(['',f'每种尺寸计划 {quota} 题。整图分母为已完成题数，PA 为位置准确率。', ''])
        for grid,group in groups.items():
            if not group:
                continue
            timed = [row for row in group if 'seconds' in row]
            if not timed:
                continue
            actions = Counter(row['trace']['actions'][-1] for row in timed)
            totals = {method:sum(row['seconds']['shared']+row['seconds'][method] for row in timed) for method in ('gate','controller')}
            gains = sum(row['scores']['controller']['em'] and not row['scores']['quick']['em'] for row in group)
            losses = sum(not row['scores']['controller']['em'] and row['scores']['quick']['em'] for row in group)
            wins = sum(row['scores']['controller']['em'] and not row['scores']['gate']['em'] for row in group)
            harms = sum(not row['scores']['controller']['em'] and row['scores']['gate']['em'] for row in group)
            lines.append(f"- {grid}×{grid} 共 {len(timed)} 题有计时。门控全搜索平均 {totals['gate']/len(timed):.3f} 秒，选择性复核平均 {totals['controller']/len(timed):.3f} 秒。相对快速拼接纠正 {gains} 题、误改 {losses} 题，相对门控全搜索多对 {wins} 题、少对 {harms} 题。直接达到代价下界 {actions['accept_optimal']} 题，双路径一致后接受 {actions['accept_agreement']} 题。")
            if split=='validation' and len(timed)==quota:
                low,high = speed_interval(timed)
                lines.append(f"- {grid}×{grid} 平均耗时比为 {totals['gate']/totals['controller']:.2f} 倍，按题配对重采样的 95% 区间为 [{low:.2f}, {high:.2f}]。与快速拼接和门控全搜索相比，整图成败的双侧精确 McNemar 检验分别为 p={paired_p(gains,losses):.4g}、p={paired_p(wins,harms):.4g}。")
        if split=='train':
            for grid, records in local.items():
                keys = [key for key in records if (split,grid,key) in rows]
                if keys:
                    matched = [rows[split,grid,key] for key in keys]
                    wins = sum(not records[key]['exact_positions'] and rows[split,grid,key]['scores']['controller']['em'] for key in keys)
                    losses = sum(records[key]['exact_positions'] and not rows[split,grid,key]['scores']['controller']['em'] for key in keys)
                    significance = f'，配对双侧精确检验 p={paired_p(wins,losses):.4g}' if len(keys)==quota else ''
                    lines.append(f"- {grid}×{grid} 本机双方已跑相同 {len(keys)} 题，原版拼对 {sum(records[key]['exact_positions'] for key in keys)} 题，选择性复核拼对 {count_em(matched,'controller')} 题{significance}。")
        lines.append('')


def revisit(lines, comparison, revised, confirmed):
    lines.extend(['## 搜索失败后重新观察轮廓','',
        '当初次提取失败、缺少完整布局或找不到满足凹凸约束的解时，重新读取原图。利用四周边界数与相向的凹凸总数约束，重建碎片轮廓后再调用同一个 CNN。仅在重试给出可用布局时替换初始预测。', '',
        '| 清单 | 尺寸 | 已跑 | 快速拼接 | 门控全搜索 | 选择性复核 | 复核＋重看 | 重看后 PA | 重看次数 | 比全搜索多对 / 少对 | 配对 p |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for title,split,source,other,quota in [('开发验证','validation',comparison,revised,60),('固定训练','train',comparison,revised,500),('另留验证','validation',confirmed,confirmed,94)]:
        for g in (4,8,16):
            keys = sorted(k for k in other if k in source and k[:2]==(split,g))
            if not keys:
                continue
            first = [source[k] for k in keys]
            last = [other[k] for k in keys]
            after = [r['scores']['reobserve'] for r in last]
            before = [r['scores']['gate'] for r in first]
            gains = sum(a['em'] and not b['em'] for a,b in zip(after,before))
            losses = sum(b['em'] and not a['em'] for a,b in zip(after,before))
            count = sum('trace' in row.get('revision',row) for row in last)
            p = f'{paired_p(gains,losses):.4g}' if len(keys)==quota else '—'
            pa = sum(a['hits'] for a in after)/(len(keys)*g*g)
            lines.append(f"| {title} | {g}×{g} | {len(keys)}/{quota} | {count_em(first,'quick')} | {count_em(first,'gate')} | {count_em(first,'controller')} | {count_em(last,'reobserve')} | {pa:.4%} | {count} | {gains} / {losses} | {p} |")
    lines.extend(['','轮廓模板取自每种尺寸的一张训练布局 `DIV2K_0018`，未用该图答案。模板依赖 JigShape 当前版式。固定训练与开发验证上的比较为探索性结果。', '',
        '另留验证使用剩余 94 个源图 ID，每个尺寸各 94 题。提前指定 16×16 整图正确率与门控全搜索的双侧精确 McNemar 检验为主分析。所有方法均保留失败题。',''])
    for grid in (4,8,16):
        timed = [row for (_,g,_),row in confirmed.items() if g==grid]
        if len(timed)==94:
            gate,policy = [statistics.mean(r['seconds']['shared']+r['seconds'][m] for r in timed) for m in ('gate','reobserve')]
            lines.append(f'- 另留验证 {grid}×{grid} 平均用时，门控全搜索 {gate:.3f} 秒，复核加重看 {policy:.3f} 秒。')
    lines.append('')


def recovery(lines, rows, title):
    lines += [f'### {title}', '', '| 尺寸 | 已处理 / 计划 | 不适用 | 初始正确 | 交换修复后正确 | 联合修复后正确 | 交换 / 联合中位毫秒 | 联合误改初始正确题 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for grid in (8,16):
        group = [row for (_,size,_),row in rows.items() if size==grid]
        usable = [row for row in group if 'scores' in row]
        if not usable:
            continue
        times = [statistics.median(row['seconds']['corrupt_'+method] for row in usable)*1000 for method in ('swap','revise')]
        harms = sum(row['scores']['clean']['em'] and not row['scores']['clean_revise']['em'] for row in usable)
        lines.append(f"| {grid}×{grid} | {len(group)}/60 | {len(group)-len(usable)} | {count_em(usable,'clean')} | {count_em(usable,'corrupt_swap')} | {count_em(usable,'corrupt_revise')} | {times[0]:.2f} / {times[1]:.2f} | {harms} |")
    lines.append('')


def report():
    state = read(OUT/'baseline.json')
    comparison = load_rows('comparison')
    first = load_rows('recovery')
    second = load_rows('recovery-new')
    revised = load_rows('reobserve')
    confirmed = load_rows('confirmation')
    if confirmed:
        approved = {(r['split'],r['grid'],r['source']):r for r in checked_confirmation()}
        require(all(approved.get(key)==row['spec'] for key,row in confirmed.items()),
                'Validation record outside the approved evaluation manifest')
    done = state['status']=='complete' and len(comparison)==len(revised)==1680 and len(first)==len(second)==120 and len(confirmed)==282
    if len(comparison)==len(revised)==1680 and len(confirmed)==282:
        if not (OUT/'checked.json').exists() or not read(OUT/'checked.json')['complete']:
            from check import main as audit_neural
            audit_neural()
    lines = ['# AutoJigsaw 本机实验记录','',f"更新时间 {datetime.now():%Y-%m-%d %H:%M:%S}。{'全部批次完成。' if done else '阶段数据，未完成的组会随进度更新。'}",'']
    lines += ['**评测范围**　[泛化成绩](validation.md)只采用通过[训练隔离检查](isolation/audit.md)的 94 个另留验证 ID，共 282 题。原版 500 个 ID 全部来自官方训练集，下面的复现与训练集诊断不进入泛化成绩。','']
    local = baseline(lines,state)
    if (OUT/'checked.json').exists():
        audit = read(OUT/'checked.json')
        total = sum(s['predictions'] for s in audit['sets'].values())
        lines.extend([f"独立验算于 {audit['updated']} 完成，按坐标重算的 {total:,} 份神经方法预测均与保存分数一致，验证 ID 分组无交叉。{'全部神经批次已验算。' if audit['complete'] else '后续新增结果将在各神经批次齐备后再次验算。'}",''])
    for grid in (4,8,16):
        entry = state['grids'].get(str(grid),{})
        if entry.get('audited'):
            record = entry['summary']
            lines.append(f"- {grid}×{grid} 本机完整批次通过审计，位置 {record['correct_positions']}/{record['expected_pieces']}，整图 {record['exact_position_matches']}/500，与发布记录有 {len(entry['changes'])} 道题不同。")
    lines.append('')
    if state.get('error'):
        lines += [f"原版复跑中断，错误为 `{state['error']}`。",'']
    revisit(lines,comparison,revised,confirmed)
    compare(lines,comparison,local)
    lines += ['## 人工错位诊断','', '在完整预测中选取三块同形碎片循环换位，两个修复算法都只读取当前布局与接缝代价。无完整初始布局或无三块同形碎片的题单列为不适用。误改通过另行处理干净初始布局测量。', '']
    recovery(lines,first,'第一版，门控全搜索初始布局')
    recovery(lines,second,'第二版，另选 60 个验证 ID，快速拼接初始布局')
    lines += ['两版起点和样本不同，只在各自实验内对比原有交换修复。第二版对相邻碎片显式试换，按新布局重新计算接缝总成本，只接受整体代价下降的修改。','',
              '## 解读范围','',
              '- `chosen.pt` 用于所有神经方法。固定融合与三个重排方法共享原搜索和候选集。门控全搜索与选择性复核共享视觉特征及门控代价，后者单独构造代价表。',
              '- 选择性复核先拼接，再检查水平和垂直一一分配的代价下界。有冲突时用方形绕行路径验证，分歧时重新搜索并比较不同布局。达到下界仅表示给定代价下最优，不能保证真值正确。',
              '- 时间包含共享图像处理、神经评分及各自搜索，排除下载、加载权重和答案计分。开发对照固定先运行全搜索，另留验证逐题交替执行顺序。计时受并发任务和缓存影响。耗时区间用 2,000 次配对重采样，种子 20261214。各尺寸分别检验，未校正多重比较，未发现差异不能证明等效。',
              '- 原版与神经方法使用不同的图像前端和求解器。原版 500 个 ID 全部来自 CNN 主训练所用的官方 train 划分。不能将两系统差值归因于某个模块或视为独立测试表现。',
              '- 额外验证按源图排除 mini 包的开发、测试和演示清单。第一组按 20261214 哈希选 60 个 ID，第二组额外排除第一组并按 20261214-v2 选 60 个 ID。未核实更早实验是否曾使用这些 ID。',
              f"- 对照中有 {sum('error' in row for row in comparison.values())} 题发生整题执行异常。单方法失败也保留在对应分母内。"]
    write(OUT/'report.md','\n'.join(lines)+'\n')
    return done, (state['status'],sum(map(len,local.values())),len(comparison),len(first),len(second),len(revised),len(confirmed))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--follow',action='store_true')
    args = parser.parse_args()
    previous = None
    while True:
        done, progress = report()
        if progress != previous:
            previous = progress
            last_change = time.monotonic()
            print(datetime.now(),progress,flush=True)
        if done or not args.follow or progress[0]=='interrupted':
            break
        if time.monotonic()-last_change>3600:
            raise TimeoutError('No recorded progress for one hour')
        time.sleep(90)
