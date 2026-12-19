"""Read the completed, source-isolated run. Never launch inference or training."""
from collections import Counter
import csv
from io import StringIO
import sys
import time

from ambiguity import inspect
from check import verify
from separated_data import BASE, ROOT, TEST, TRAIN, digest, folder, freeze, read, require, write


def baseline(g, specs):
    data = read(BASE/f'docs/results/mask-frame-v1/{g}x{g}/per_sample.json')['samples']
    by_source = {r['sample_id']:r for r in data}
    require(len(data)==len(by_source)==500 and set(by_source)=={s['source'] for s in specs},'Zolver IDs')
    return by_source


def describe(record, ref):
    spec = record['spec']
    g = spec['grid']
    scores = record['scores']
    q,c,f = [scores[m] for m in ('quick','controller','reobserve')]
    trace = record.get('trace',{})
    actions = trace.get('actions',['error'])
    revisited = 'trace' in record['revisit'] or 'error' in record['revisit']
    wrong = g*g-f['hits']
    prediction = record['predictions']['reobserve']
    if f['em']:
        kind = '全对'
    elif prediction['status']!='ok':
        kind = '未成功输出'
    elif not f['valid']:
        kind = '布局不合法'
    elif inspect(record)['only_indistinguishable']:
        kind = '仅像素相同的碎片互换'
    elif wrong==2:
        kind = '两块互换'
    elif wrong<=5:
        kind = '错位 3～5 块'
    else:
        kind = '错位至少 6 块'
    z = ref['status'] if ref['status']!='ok' else ('布局不合法' if not ref['valid_layout'] else
        '全对' if ref['exact_positions'] else '合法但错位')
    return dict(grid=g,source=spec['source'],zolver=z,z_hits=ref['correct_positions'],z_em=ref['exact_positions'],
                gate_em=scores['gate']['em'],quick_em=q['em'],quick_valid=q['valid'],controller_em=c['em'],
                final_em=f['em'],final_hits=f['hits'],error=kind,conflicts=len(trace.get('conflicts',[])),
                decision=actions[-1],reopen='reopen_search' in actions,revisit=revisited)


def paired(rows, before, after):
    win = sum(not r[before] and r[after] for r in rows)
    loss = sum(r[before] and not r[after] for r in rows)
    return win,loss


def analyze(g,rows):
    title = f'{g}×{g}'
    errors = Counter(r['error'] for r in rows if not r['final_em'])
    failure = sum(errors.values())
    recovered = Counter(r['zolver'] for r in rows if r['final_em'] and not r['z_em'])
    names = {'geometry_failed':'几何放置失败','preprocess_failed':'预处理失败',
             'extraction_failed':'提取失败','timeout':'超时'}
    def distribution(counts):
        return '、'.join(f'{names.get(k,k)} {v} 题' for k,v in counts.most_common()) or '无'
    wins,losses = paired(rows,'gate_em','final_em')
    fixed,broken = paired(rows,'quick_em','controller_em')
    seen,hurt = paired(rows,'controller_em','final_em')
    quick_errors = [r for r in rows if r['quick_valid'] and not r['quick_em']]
    agree = [r for r in rows if r['decision']=='accept_agreement']
    missed = [r for r in agree if not r['quick_em']]
    reopened = [r for r in rows if r['reopen']]
    lines = [f'### {title}', '', f'Zolver 未拼对、最终方案拼对的题目按原状态分为{distribution(recovered)}。', '',
             f'最终方案仍有 {failure} 题未全对。其中{distribution(errors)}。','',
             f'- 快速拼接给出合法布局却拼错 {len(quick_errors)} 题。其中 {sum(r["conflicts"]>0 for r in quick_errors)} 题出现邻接分歧，{sum(r["reopen"] for r in quick_errors)} 题进入完整搜索。',
             f'- 两条路径给出相同布局后直接接受 {len(agree)} 题，其中 {len(missed)} 题判断有误。',
             f'- 共 {len(reopened)} 题重开完整搜索。从快速拼接到复核，{fixed} 题从错变对，{broken} 题从对变错。',
             f'- 尝试重看轮廓 {sum(r["revisit"] for r in rows)} 题。与复核后相比，{seen} 题从错变对，{hurt} 题从对变错。',
             f'- 与共用同一网络的门控 CNN 全搜索相比，最终方案多拼对 {wins} 题，另有 {losses} 题由对变错，净变化 {wins-losses:+d} 题。','']
    if missed:
        lines += ['一致仍会出错。两条推理路径共享接缝证据，可能重复同一判断。','']
    if errors['仅像素相同的碎片互换']:
        lines += ['部分身份错误无法仅靠碎片外观区分。这里保留严格计分，避免把视觉等价直接当成位置全对。','']
    examples = [('最常见的残余错误',[r for r in rows if errors and r['error']==errors.most_common(1)[0][0]]),
                ('路径一致仍误判',missed),('复核纠正已填满的初判',[r for r in quick_errors if r['controller_em'] and r['final_em']]),
                ('重看后纠正',[r for r in rows if not r['controller_em'] and r['final_em']]),
                ('Zolver 全对但最终方案出错',[r for r in rows if r['z_em'] and not r['final_em']])]
    used = set()
    for label,group in examples:
        r = next((x for x in group if x['source'] not in used),None)
        if r is None:
            continue
        s = r['source']
        used.add(s)
        lines.append(f"- {label}。[`{s}`](predictions/{g}-{s}.json) 的 Zolver 正确位置为 {r['z_hits']}/{g*g}，最终为 {r['final_hits']}/{g*g}（{r['error']}）。初判轨迹记录 {r['conflicts']} 处邻接分歧。")
    return lines+['']


def report(root=ROOT):
    _,test = freeze()
    scores = read(root/'scores.json')
    require(scores['completed']==1500,'Waiting for all puzzles')
    cfg = root/'predictions/settings.json'
    settings = read(cfg)
    run = digest(cfg)
    require(settings['test']==TEST and read(root/'settings.json')['train']==TRAIN and
            settings['checkpoint']==digest(root/'model.pt') and settings['ledger']==digest(root/'updates.jsonl'),
            'Mismatched run')
    rows,details = [],[]
    lines = ['# 拼图重建中的冲突检测与纠错', '',
             '比较固定方向的 Zolver 与门控 CNN 加选择性复核、轮廓重看的完整系统。每种尺寸在同样 500 题上逐题配对。', '',
             '| 尺寸 | Zolver 位置 | 最终位置 | 差值（百分点） | Zolver 整图 | 最终整图 | 差值（百分点） | 错转对 / 对转错 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    if root!=ROOT:
        meta = read(root/'snapshot.json')
        require(meta['model']==settings['checkpoint'] and meta['ledger']==settings['ledger'],'Snapshot mismatch')
        lines[0] += ' · 半量快照'
        lines[2:2] = [f"本次使用主训练处理 {meta['processed']:,}/89,968 题后的快照，含预热累计更新 {meta['step']:,} 次，输入失败 {meta['failed']} 次。测试仍覆盖全部 1,500 题。",'']
    for g in (4,8,16):
        specs = [s for s in test if s['grid']==g]
        prior = baseline(g,specs)
        group = []
        for spec in specs:
            s = spec['source']
            record = read(root/f'predictions/{g}-{s}.json')
            require(record['spec']==spec and record['run_id']==run,s)
            truth = read(folder(spec)/'ground_truth.json')['id_to_position']
            for m in ('quick','controller','gate','reobserve'):
                require(verify(record['predictions'][m],truth,g)==record['scores'][m],(s,m))
            group.append(describe(record,prior[s]))
        rows.extend(group)
        a,b = [scores['grids'][str(g)][m] for m in ('baseline','reobserve')]
        for prefix,summary in [('z',a),('final',b)]:
            require(sum(r[prefix+'_hits'] for r in group)==summary['hits'] and
                    sum(r[prefix+'_em'] for r in group)==summary['exact'],(g,prefix))
        w,l = paired(group,'z_em','final_em')
        lines.append(f"| {g}×{g} | {a['pa']:.2%} | {b['pa']:.2%} | {100*(b['pa']-a['pa']):+.2f} | "
                     f"{a['em']:.2%} | {b['em']:.2%} | {100*(b['em']-a['em']):+.2f} | {w} / {l} |")
        details.extend(analyze(g,group))
    lines += ['', 'Zolver 采用原仓库逐题发布记录。位置准确率以全部碎片为分母，整图要求所有身份和坐标正确。失败保留在分母中。差值由未舍入的分数计算。', '',
              '## 从初判到纠错','', '快速拼接先给出假设。复核比较全局一一匹配与初判中的邻接关系，必要时沿相邻行列绕行验证，仍有分歧时再搜索。找不到合法布局时，系统尝试重新提取轮廓。以下分析使用已保存的决策轨迹，答案仅用于事后判断对错。', '',*details,
              '## 认知推理的证据与边界','']
    bad = [r for r in rows if r['quick_valid'] and not r['quick_em']]
    fixed = sum(r['controller_em'] for r in bad)
    missed = sum(r['decision']=='accept_agreement' for r in bad)
    lines += [f'按题次合计，快速拼接有 {len(bad)} 次填满且合法却拼错，复核纠正了其中 {fixed} 次。另有 {missed} 次在两条路径一致时接受了错误初判。能否识别看似完整的错误，是衡量自我监控能力的关键。', '',
              '与 Zolver 的差异同时包含感知、约束和搜索的变化。评价复核本身要看同一网络下从初判到复核的双向变化，并与门控全搜索对照。规则触发的检查和重看体现了按证据调整推理过程，无法据此认定系统理解了图像语义。','',
              '本轮按源图隔离训练，部分测试题曾用于历史方案分析。像素相同指按版式裁去每格四周 6 像素后逐字节相同。典型案例取各类按清单顺序的首个未重复样本。', '',
              '[各方法完整成绩](scores.md) · [逐题明细](cases.csv) · [数据核验](verified.json)']
    data = StringIO(newline='')
    writer = csv.DictWriter(data,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    if root!=ROOT:
        lines[-1] = lines[-1].replace('(verified.json)','(../verified.json)')
    write(root/'cases.csv','\ufeff'+data.getvalue())
    write(root/'report.md','\n'.join(lines)+'\n')
    print('Report ready',len(rows),flush=True)


if __name__=='__main__':
    if '--follow' in sys.argv:
        print('Waiting for 1500 verified scores',flush=True)
        while not (ROOT/'scores.json').exists() or read(ROOT/'scores.json')['completed']!=1500:
            time.sleep(30)
    report()
