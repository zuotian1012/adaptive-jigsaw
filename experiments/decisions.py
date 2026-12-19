"""Compare review decisions against replayed policies using the same predictions."""
from collections import Counter
from math import comb
from pathlib import Path
import sys
import time
from report import OUT,load_rows,paired_p,write


def capture_tail(n,gains,k,successes):
    return sum(comb(gains,i)*comb(n-gains,k-i) for i in range(successes,min(k,gains)+1))/comb(n,k)


def build():
    data = load_rows('comparison')
    new = load_rows('confirmation')
    lines = ['# 什么时候值得再想一次','',
             '以下对照只用原 CNN 的快速拼接、门控全搜索和选择性复核，未加轮廓重建。每种方法按相同题目配对。只补残图和随机复核是用已保存预测作的反事实计算，未额外运行求解器。','',
             '| 清单 | 尺寸 | 题数 | 快速正确 | 只补残图正确 | 冲突复核正确 | 全搜索正确 | 重开搜索次数 | 其中初始布局完整 | 复核比只补残图多对 / 少对 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    details = []
    tests = []
    for label,rows,split,quota in [('开发验证',data,'validation',60),('固定训练',data,'train',500),('另留验证',new,'validation',94)]:
        for grid in (4,8,16):
            group = [row for (part,g,_),row in rows.items() if (part,g)==(split,grid)]
            n = len(group)
            if not n:
                continue
            c = Counter()
            for row in group:
                scores = row['scores']
                quick,gate,policy = [scores[m]['em'] for m in ('quick','gate','controller')]
                valid = scores['quick']['valid']
                simple = quick if valid else gate
                trace = row.get('trace',{})
                opened = 'reopen_search' in trace.get('actions',[])
                c.update(dict(quick=quick,gate=gate,policy=policy,simple=simple,open=opened,
                              full=valid and opened,possible=not quick and gate,captured=opened and not quick and gate,
                              wins=not simple and policy,losses=simple and not policy))
                if valid and quick!=policy:
                    details.append(f"| {label} | {grid}×{grid} | `{row['spec']['source']}` | {scores['quick']['hits']} → {scores['controller']['hits']} | {len(trace.get('conflicts',[]))} | {trace.get('winner','—')} |")
            lines.append(f"| {label} | {grid}×{grid} | {n}/{quota} | {c['quick']} | {c['simple']} | {c['policy']} | {c['gate']} | {c['open']} | {c['full']} | {c['wins']} / {c['losses']} |")
            if n==quota and c['possible']:
                expected = c['possible']*c['open']/n
                tail = capture_tail(n,c['possible'],c['open'],c['captured'])
                tests.append(f"| {label} | {grid}×{grid} | {c['captured']}/{c['possible']} | {expected:.2f} | {tail:.3g} | {paired_p(c['wins'],c['losses']):.4g} |")
    lines.extend(['','只补残图在快速布局无效时直接使用已保存的门控全搜索输出，其余情况保留快速布局。冲突复核可以检查已经填满的拼图。两者对完整布局的差异反映额外检查的边际作用。','',
                  '## 是否把计算用在能改对的题上','',
                  '| 清单 | 尺寸 | 选中的可救题 / 全部可救题 | 随机抽同样数量的题预计选中 | 随机达到该覆盖数的概率 | 相对只补残图的整图配对 p |',
                  '|---|---|---:|---:|---:|---:|',*tests,'',
                  '可救题指快速整图错、全搜索整图对。对每组实际重开搜索的次数，按无放回均匀抽样的超几何分布计算覆盖概率。这里仅对齐调用次数，未对齐单题时间。随机基准并不知道布局是否完整，因此覆盖明显优于随机也不能证明优于只补残图。最后一列为双侧精确 McNemar 检验。表内均为探索性分析。','',
                  '## 已有完整布局且整图成败发生改变的题','',
                  '| 清单 | 尺寸 | 来源 | 正确位置数 | 初始冲突数 | 采用的布局 |','|---|---|---|---:|---:|---|',*sorted(details),''])
    write(OUT/'decisions.md','\n'.join(lines))
    return len(data)+len(new)


if __name__=='__main__':
    previous = -1
    while True:
        n = build()
        if n!=previous:
            previous = n
            changed = time.monotonic()
            print(n,flush=True)
        if n==1962 or '--follow' not in sys.argv:
            break
        if time.monotonic()-changed>3600:
            raise TimeoutError('No new inputs in one hour')
        time.sleep(120)
