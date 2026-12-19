"""Watch the live training process, freeze the first checkpoint at half and score it."""
import ast
from datetime import datetime, timedelta
import os
import subprocess
import time
import traceback

from separated_data import ROOT, HERE, MINI, read, write, require

HALF = ROOT/'half'
TOTAL, WARMUP, PERIOD = 89968, 768, 64
TARGET = ((TOTAL//2 + WARMUP + PERIOD-1)//PERIOD)*PERIOD-WARMUP
TMP = HERE.parent/'tmp'


def pin(destination):
    # The trainer replaces resume.pt atomically. A hard link pins its old file
    # without holding a read handle that could block the next Windows rename.
    target = destination/'resume.pt'
    if not target.exists():
        os.link(ROOT/'resume.pt',target)


def speed(p,now):
    log = TMP/'separated-train.log'
    with log.open('rb') as f:
        f.seek(max(0,log.stat().st_size-256*1024))
        lines = f.readlines()[1:]
    samples = []
    for line in reversed(lines):
        if not line.startswith(b"{'phase': 'training'") or not line.endswith(b'\n'):
            continue
        row = ast.literal_eval(line.decode('ascii'))
        if row['pid']!=p['pid'] or row['session_cases']<192:
            break
        age = (now-datetime.fromisoformat(row['updated'])).total_seconds()
        samples.append((age,p['full_processed']-row['full_processed']))
        if age>=1800:
            break
    if samples and samples[-1][0]>0 and samples[-1][1]>=128:
        age,n = samples[-1]
        return n/age,n
    return None,0


def render(stage):
    import psutil
    p = read(ROOT/'progress.json')
    require(p['planned']==TOTAL,'Training plan changed')
    now = datetime.now()
    done = p['full_processed']
    lag = (now-datetime.fromisoformat(p['updated'])).total_seconds()
    try:
        alive = any(arg.replace('\\','/').endswith('experiments/separated_train.py')
                    for arg in psutil.Process(p['pid']).cmdline())
    except psutil.NoSuchProcess:
        alive = False
    except psutil.AccessDenied:
        alive = psutil.pid_exists(p['pid'])
    health = ('已完成' if p['phase']=='trained' else '进程已退出，等待恢复' if not alive else
              '进程在运行，超过 3 分钟没有更新' if lag>180 else '运行中')
    meta = read(HALF/'snapshot.json') if (HALF/'snapshot.json').exists() else None
    scores = read(HALF/'scores.json') if (HALF/'scores.json').exists() else {}
    n = scores.get('completed',0)
    remaining = max(0,TARGET-done)
    lines = ['# 半量训练与同题评测', '',f'**{stage}**　·　{now:%Y-%m-%d %H:%M:%S}（新加坡时间，UTC+8）','',
             '| 阶段 | 已处理 | 进度 |','|---|---:|---:|',
             f'| 半量目标 | {min(done,TARGET):,} / {TARGET:,} | {min(1,done/TARGET):.2%} |',
             f'| 原全量训练 | {done:,} / {TOTAL:,} | {done/TOTAL:.2%} |',
             f'| 半量权重评测 | {n:,} / 1,500 | {n/1500:.2%} |','',
             f"原训练{health}。最近更新于 {p['updated'].replace('T',' ')}，含预热已更新权重 {p['updates']:,} 次，输入失败 {p['failed_inputs']} 次。",'']
    if remaining and not meta:
        rate,count = speed(p,now)
        lines += [f'距离半量快照还需处理 **{remaining:,} 题**。','']
        if rate and alive and lag<=180:
            eta = now+timedelta(seconds=remaining/rate)
            low,high = eta+timedelta(hours=1.5),eta+timedelta(hours=3)
            lines += [f'最近 {count:,} 题平均每秒 {rate:.2f} 题。预计 **{eta:%m 月 %d 日 %H:%M}** 保存快照。', '',
                      f'评测按 1.5～3 小时估算，预计 {low:%m 月 %d 日 %H:%M} 至 {high:%m 月 %d 日 %H:%M} 出齐成绩。网速和并行搜索耗时会影响估计。','']
        else:
            lines += ['等待训练稳定更新后重新估算时间。','']
    if meta:
        lines += [f"快照保存于 {meta['saved'].replace('T',' ')}。累计更新 {meta['step']:,} 次，输入失败 {meta['failed']} 次。",'',
                  '[续训检查点](resume.pt) · [评测权重](model.pt) · [快照记录](snapshot.json)','']
    if scores:
        lines += ['## 同题对照','','每组满 500 题后显示位置准确率和整图正确率。完整方案采用选择性复核和轮廓重看。','',
                  '| 尺寸 | 进度 | Zolver 位置 / 整图 | 完整方案位置 / 整图 |','|---|---:|---:|---:|']
        for g in ('4','8','16'):
            result = scores['grids'].get(g,{})
            def display(method):
                s = result.get(method)
                return f"{s['pa']:.2%} / {s['em']:.2%}" if s else '待完成'
            lines.append(f"| {g}×{g} | {scores['counts'][g]}/500 | {display('baseline')} | {display('reobserve')} |")
        lines += ['', '[九种方案的完整计分](scores.md)','']
    if (HALF/'report.md').exists():
        lines += ['[Zolver 对比、典型错误与认知推理分析](report.md) · [逐题明细](cases.csv)','']
    lines += ['## 取样规则','',f'主训练的 50% 为 {TOTAL//2:,} 题。原程序每 64 题保存一次，选用首个达到半量的检查点，即 {TARGET:,} 题（{TARGET/TOTAL:.3%}）。预热 768 次单列。半量只改变训练量，测试仍使用三个尺寸的全部 1,500 题。','',
              '[原训练实时进度](../status.md) · [数据核验](../verified.json) · [运行说明](../../README.md)']
    for attempt in range(5):
        try:
            write(HALF/'status.md','\n'.join(lines)+'\n')
            return
        except PermissionError:
            time.sleep(.1)
    print(now,'Status page busy, retry on next update',flush=True)


def follow():
    import msvcrt
    HALF.mkdir(exist_ok=True)
    with (HALF/'watch.lock').open('a+b') as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except PermissionError:
            print('Half-run watcher already active',flush=True)
            return
        print(datetime.now(),'Watching for checkpoint',TARGET,flush=True)
        last = -100.
        while not (HALF/'resume.pt').exists():
            p = read(ROOT/'progress.json')
            done = p['full_processed']
            if done>=TARGET:
                pin(HALF)
                print(datetime.now(),'Pinned checkpoint',done,flush=True)
                break
            if time.monotonic()-last>=15:
                render('等待半量快照')
                last = time.monotonic()
            time.sleep(.25 if TARGET-done<=512 else 5)
        render('半量快照已保留，正在核验')
        if not (HALF/'scores.json').exists() or read(HALF/'scores.json')['completed']!=1500:
            for attempt in range(3):
                print(datetime.now(),'Half evaluation',attempt+1,flush=True)
                cmd = [str(MINI/'.venv/Scripts/python.exe'),'-u',str(HERE/'separated_eval.py'),'--half']
                with (TMP/'half-eval.log').open('ab') as log,(TMP/'half-eval.err').open('ab') as err:
                    proc = subprocess.Popen(cmd,stdout=log,stderr=err,cwd=HERE.parent,
                                            creationflags=subprocess.CREATE_NO_WINDOW)
                    while proc.poll() is None:
                        render('正在评测半量快照' if (HALF/'scores.json').exists() else '正在核验快照和训练记录')
                        try:
                            proc.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            pass
                if proc.returncode==0:
                    break
                if attempt==2:
                    raise RuntimeError('Evaluation stopped. See tmp/half-eval.err')
                render('评测中断，准备从已有预测继续')
                time.sleep(30)
        render('正在汇总典型错误和认知推理分析')
        from separated_report import report
        report(HALF)
        render('半量评测和分析已完成')


if __name__=='__main__':
    try:
        follow()
    except Exception:
        write(HALF/'error.txt',traceback.format_exc())
        render('半量流程已中断，请查看 [错误记录](error.txt)')
        raise
