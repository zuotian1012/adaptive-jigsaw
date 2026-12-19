"""Show live progress and resume on explicit download failures only."""
import ast
from datetime import datetime, timedelta
import subprocess
import sys
import time

import psutil
from separated_data import HERE, ROOT, read, write


def refresh():
    p = read(ROOT/'progress.json')
    scored = ROOT/'scores.json'
    n = read(scored)['completed'] if scored.exists() else 0
    done = p['full_processed']
    try:
        live = any(arg.replace('\\','/').endswith('experiments/separated_train.py')
                   for arg in psutil.Process(p['pid']).cmdline())
    except psutil.NoSuchProcess:
        live = False
    except psutil.AccessDenied:
        live = psutil.pid_exists(p['pid'])
    now = datetime.now()
    phase = ('评测完成' if n==1500 else '进程已退出' if not live else
             '评测中' if p['phase']=='trained' else '训练中')
    lines = [f'# 同题实验进度 · {phase}', '', f'刷新于 {now:%Y-%m-%d %H:%M:%S}（北京时间）', '',
             f"- 训练进度最后写入于 {p['updated'].replace('T',' ')}",
             f"- 预热 {p['warmup']}/768，全量 {done:,}/{p['planned']:,}（{done/p['planned']:.2%}）",
             f"- 含预热共更新 {p['updates']:,} 次，提取失败 {p['failed_inputs']} 次",
             f'- Zolver 同题评测已汇总 {n:,}/1,500 题，三个尺寸各 500 题。']
    log = HERE.parent/'tmp/separated-train.log'
    if live and p['phase']=='training' and done>128 and log.exists():
        with log.open('rb') as f:
            f.seek(max(0,log.stat().st_size-1024*256))
            entries = f.readlines()[1:]
        for entry in entries:
            if not entry.startswith(b"{'phase': 'training'") or not entry.endswith(b'\n'):
                continue
            prev = ast.literal_eval(entry.decode('ascii'))
            if prev['pid']!=p['pid'] or prev['full_processed']<128 or prev['session_cases']<192:
                continue
            duration = p['seconds']-prev['seconds']+max(0,(now-datetime.fromisoformat(p['updated'])).total_seconds())
            count = done-prev['full_processed']
            if duration>0 and count>=128:
                rate = count/duration
                remaining = (p['planned']-done)/rate
                eta = now+timedelta(seconds=remaining)
                lines += ['',f'最近 {count:,} 道在线训练题平均每秒 {rate:.2f} 题。按此速率，训练还需约 {remaining/3600:.1f} 小时，预计 {eta:%m 月 %d 日 %H:%M} 结束。网络波动会影响估计。']
            break
    if live and p['phase']=='training' and p['session_cases']<320:
        lines += ['', '恢复后正在读取预取数据，等在线读取速度稳定后更新估算。']
    if (ROOT/'report.md').exists():
        lines += ['', '[同题对比与认知推理分析](report.md)']
    if scored.exists():
        lines += ['', '[查看已完成尺寸的成绩](scores.md)']
    else:
        lines += ['', '训练结束后自动核查训练记录并开始评测。评测另需约 1.5～3 小时，主要取决于 16×16 搜索耗时。']
    lines += ['', '[训练和测试清单核验](verified.json) · [实验说明](../README.md)']
    write(ROOT/'status.md','\n'.join(lines)+'\n')
    return live,n,p


def main():
    retries = 0
    while True:
        live,n,p = refresh()
        if '--follow' not in sys.argv or n==1500:
            return
        if not live:
            err = ROOT/'interruption.txt'
            if (datetime.now()>=datetime(2026,12,15,23,59) or p['phase']=='trained'
                or not err.exists() or err.stat().st_mtime<(ROOT/'progress.json').stat().st_mtime
                or 'RuntimeError: Download failed for ' not in err.read_text('utf8').splitlines()[-1]):
                return
            retries += 1
            print(datetime.now(),'Download retry',retries,flush=True)
            time.sleep(min(60*retries,300))
            if datetime.now()>=datetime(2026,12,15,23,59):
                return
            if read(ROOT/'progress.json')!=p:
                continue
            tmp = HERE.parent/'tmp'
            with (tmp/'separated-train.log').open('ab') as log, (tmp/'separated-train.err').open('ab') as errors:
                subprocess.Popen([sys.executable,'-u',str(HERE/'separated_train.py')],cwd=HERE.parent,
                                 stdout=log,stderr=errors,creationflags=subprocess.CREATE_NO_WINDOW)
        time.sleep(30)


if __name__=='__main__':
    main()
