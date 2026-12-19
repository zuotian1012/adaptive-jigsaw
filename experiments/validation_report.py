"""Paired analysis of the fully frozen 94-source validation group."""
from statistics import mean
import random
from report import HERE,OUT,load_rows,paired_p,write
from check import read,verify
from exclude_overlap import checked_confirmation,require,digest


def analyze():
    data = load_rows('confirmation')
    ordered = checked_confirmation()
    require(len(data)==len(ordered)==282,'Incomplete or unexpected validation records')
    for spec in ordered:
        key = spec['split'],spec['grid'],spec['source']
        require(data[key]['spec']==spec,'Prediction differs from approved source or input hash')
    lines = ['# 另留验证结果','',
             '94 个源图各测三种尺寸。只汇总通过[训练集隔离检查](isolation/audit.md)的官方 validation 题，固定训练清单的 1,500 题全部排除。主分析在运行前指定为 16×16 的整图成败，比较门控全搜索与选择性复核加轮廓重看。不同尺寸的同一 ID 可能相关，逐尺寸检验。','',
             '| 尺寸 | 门控整图 | 新方法整图 | 门控位置 | 新方法位置 | 多对 / 少对 | 双侧配对 p |',
             '|---|---:|---:|---:|---:|---:|---:|']
    times,details = [],[]
    for g in (4,8,16):
        rows = [data['validation',g,spec['source']] for spec in ordered if spec['grid']==g]
        assert len(rows)==94
        a,b = [[row['scores'][m] for row in rows] for m in ('gate','reobserve')]
        n = len(rows)
        gains = sum(y['em'] and not x['em'] for x,y in zip(a,b))
        losses = sum(x['em'] and not y['em'] for x,y in zip(a,b))
        count1,count2 = [sum(s['em'] for s in r) for r in (a,b)]
        h1,h2 = [sum(s['hits'] for s in r) for r in (a,b)]
        lines.append(f'| {g}×{g} | {count1}/94 | {count2}/94 | {h1}/{n*g*g} · {h1/(n*g*g):.3%} | {h2}/{n*g*g} · {h2/(n*g*g):.3%} | {gains} / {losses} | {paired_p(gains,losses):.5g} |')
        pairs = [(r['seconds']['shared']+r['seconds']['gate'],r['seconds']['shared']+r['seconds']['reobserve']) for r in rows]
        rng = random.Random(20261214)
        ratios = []
        for _ in range(10000):
            pre,post = zip(*rng.choices(pairs,k=n))
            ratios.append(sum(pre)/sum(post))
        ratios.sort()
        before,after = map(mean,zip(*pairs))
        reopened = sum('reopen_search' in r['trace']['actions'] for r in rows)
        visits = sum('trace' in r['revision'] for r in rows)
        times.append(f'| {g}×{g} | {before:.3f} | {after:.3f} | {1-after/before:.1%} | {before/after:.2f} [{ratios[249]:.2f}, {ratios[9749]:.2f}] | {reopened} | {visits} |')
        for row,x,y in zip(rows,a,b):
            s = row['spec']['source']
            pred = read(OUT/'confirmation'/f'validation-{g}-{s}.json')
            folder = HERE.parent/f'baseline-local/data/raw/JigShape/validation/grid_{g}x{g}/{s}'
            require(pred['spec']==row['spec'] and pred['scores']==row['scores'],'Mismatched prediction record')
            require(digest(folder/'layout.png')==row['spec']['layout_sha256'] and
                    digest(folder/'ground_truth.json')==row['spec']['ground_truth_sha256'],f'Input changed for {s}')
            truth = read(folder/'ground_truth.json')['id_to_position']
            for method,answer in pred['predictions'].items():
                assert verify(answer,truth,g)==pred['scores'][method]
            if x['hits']!=y['hits']:
                details.append(f"| {g}×{g} | `{s}` | {x['hits']} | {y['hits']} | {'是' if 'trace' in row['revision'] else '否'} |")
    lines.extend(['','| 尺寸 | 门控秒 / 题 | 新方法秒 / 题 | 节省时间 | 平均用时比及 95% 区间 | 重开全搜索题数 | 重看题数 |',
                  '|---|---:|---:|---:|---:|---:|---:|',*times,'',
                  '逐题交替先运行门控或复核。计时包括共享视觉处理、搜索与额外重看，排除权重加载、下载和计分。用时比为门控平均用时除以新方法平均用时。采用 10,000 次按题配对重采样，种子 20261214。后台并发实验可能影响绝对用时。', '',
                  '## 位置分不同的题目','',
                  '| 尺寸 | 源图 | 门控正确块数 | 新方法正确块数 | 重看 |','|---|---|---:|---:|---|',*details,'',
                  '另留验证与本轮其他清单按源 ID 隔离。正式分数按全部碎片 ID 的固定朝向坐标计算，所有 1,128 份预测均独立重算。方法同分不能证明等效。重看和固定轮廓重建的区别见 [消融](ablation.md)。',''])
    write(OUT/'validation.md','\n'.join(lines))


if __name__=='__main__':
    analyze()
