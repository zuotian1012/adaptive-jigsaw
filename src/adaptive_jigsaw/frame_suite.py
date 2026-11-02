"""Run and audit the authorized three-size frame-edge baseline suite."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import os
import threading
from uuid import uuid4

from .data.prepare import read_json
from .data.sample_download import ROOT
from .evaluation.batch_report import audit_batch
from .large_batch import atomic_json, run_large


def write_report(state: dict, suite: Path) -> None:
    lines = ['# 绿色主体框架 baseline 重跑', '',
             '状态：' + ('三组全部完成并复核。' if state['status']=='complete' else '进行中；只列已经完成全量复核的组。'), '',
             '固定 500 个训练 ID，分别运行 4×4、8×8、16×16。采用 `mask-frame-v1`，输入掩膜推断主体四角后切分真实轮廓，保留凸头、凹槽和原始颜色采样；原始评分、搜索和禁止旋转设置保留。', '',
             '| 尺寸 | 已记录 | 成功导出 | 合法布局 | 位置正确 | 方向邻接正确 | 整图全对 |',
             '| --- | ---: | ---: | ---: | --- | --- | --- |']
    for g in (4,8,16):
        item=state['grids'].get(str(g),{})
        if item.get('status')!='audited':
            lines.append(f'| {g}×{g} | 运行中或等待 | — | — | — | — | — |')
            continue
        s=read_json(Path(item['run_dir'])/'summary.json')
        lines.append(f"| {g}×{g} | 500 | {s['completed']} | {s['valid_layouts']} | {s['correct_positions']}/{s['expected_pieces']}（{s['position_accuracy']:.2%}） | {s['correct_directed_adjacencies']}/{s['expected_directed_adjacencies']}（{s['adjacency_recall']:.2%}） | {s['exact_position_matches']}/500（{s['exact_position_rate']:.2%}） |")
    lines += ['', '## 规则与限制', '',
              '- 预处理、提取、几何、求解失败和超时都保留在分母中。只允许整数平移，不读取真实位置决定四角或边类型。',
              '- 主体边界采用已有绿色框架的扫描线众数规则，最低支持 1/3。角点取真实轮廓上最近点，最多允许一个像素的横纵栅格偏差；每条弧包含两端角点，不用直线替代凹凸轮廓。相对主体边界不超过 1 像素的偏差按直边处理；明显同时内凹和外凸的边拒绝，不退回自由角点搜索。',
              '- 本次替换角点搜索、四边切分和边类型判断，属于几何/特征适配，不是评分算法收益。上游白色阈值提取、形态学处理及输入连通性检查仍保留，不能声称消除了所有图像识别误差。',
              '- 原始评分的两处调用保持原函数；原始边颜色采样、轮廓顺序和搜索逻辑保留。新的四边内容及端点会改变特征、候选和起始角块分类，这是本对照明确包含的变化。',
              '- 重复占位与越界不做事后修复。几何放置失败的中间拼图保存在单样本目录的 `reconstruction_before.png`；没有最终图不代表未执行求解。',
              '- 4×4 单张上限 60 秒，批内 4 张并行；8×8/16×16 上限 600 秒，分别 2/4 张并行。全部提取池 2 进程、紧凑存储、独立冷缓存。4×4 先运行，之后 8×8 与 16×16 同时运行。',
              '- 同尺寸复用旧样本清单，可做配对比较；跨尺寸同 ID 不保证图像内容相同。旧 4×4 为 mask-grid-v1，本次统一为 v2；耗时还受并行资源差异影响。',
              '- 旧 4×4 和 8×8 全量记录保留；旧 16×16 在用户要求修改后停止，已完成 85 张保留，不能当作完整 500 张对照。正式测试集未参与。',
              '', '## 运行文件', '', f'本套运行状态：`{suite.relative_to(ROOT).as_posix()}/state.json`。']
    for g,item in state['grids'].items():
        if 'run_dir' not in item:
            continue
        p=Path(item['run_dir']); rel='../'+p.relative_to(ROOT).as_posix()
        lines += ['', f'### {g}×{g}', '', f'[进度与局部汇总]({rel}/progress.json)；未完成前不作为最终准确率。']
        if item.get('status')=='audited':
            a=read_json(p/'verification.json');s=read_json(p/'summary.json')
            lines += ['', f"全部 500 条复核通过；状态分布 `{s['statuses']}`；框架审计通过 {a['frame_edge_audits_passed']} 张；本批墙钟约 {a['wall_seconds']/60:.1f} 分钟。", '',
                      f'- [汇总]({rel}/summary.json)、[逐张结果]({rel}/per_sample.json)、[完整复核及失败原因]({rel}/verification.json)。',
                      f'- [等距抽取 12 张结果合集]({rel}/representative_reconstructions.png)。']
            if (p/'incorrect_reconstructions.png').exists():
                lines.append(f'- [已导出但拼错的低分诊断样例]({rel}/incorrect_reconstructions.png)。')
    text='\n'.join(lines)+'\n'
    (suite/'report.md').write_text(text,encoding='utf-8')
    (ROOT/'docs/frame500_baseline.md').write_text(text,encoding='utf-8')


def run_suite(resume: Path | None = None) -> Path:
    out=resume.resolve() if resume else ROOT/'runs'/('frame-suite-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8])
    out.mkdir(parents=True,exist_ok=resume is not None)
    with (out/'suite.lock').open('a+b') as lock:
        lock.seek(0)
        if lock.read(1)==b'':
            lock.write(b'0');lock.flush()
        lock.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _run_suite(out,resume is not None)


def _run_suite(out: Path, resume: bool) -> Path:
    state=read_json(out/'state.json') if resume else {'status':'running','grids':{}}
    state['status']='running'
    mutex=threading.RLock()
    def update(g,**values):
        with mutex:
            state['grids'].setdefault(str(g),{}).update(values)
            atomic_json(out/'state.json',state)
            write_report(state,out)
    def run_grid(g):
        manifest=ROOT/f'configs/jigshape_train500_grid{g}_frame_v1.json'
        regions=ROOT/('configs/jigshape_train500_seed20261031_regions' if g==4 else f'configs/jigshape_train500_grid{g}_seed20261031_regions')
        previous=state['grids'].get(str(g),{}).get('run_dir')
        p=Path(previous) if previous else None
        if p is None or read_json(p/'checkpoint.json')['status']!='complete':
            p=run_large(manifest,regions,ROOT/'data/raw/JigShape',2 if g==8 else 4,resume=p,
                        on_started=lambda path:update(g,status='running',run_dir=str(path)))
        update(g,status='auditing',run_dir=str(p))
        audit_batch(p)
        update(g,status='audited')
        print(f'{g}x{g}: all 500 records completed and audited',flush=True)
    atomic_json(out/'state.json',state)
    print(f'Frame suite: {out}',flush=True)
    try:
        run_grid(4)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(run_grid,g) for g in (8,16)]
            for future in futures:
                future.result()
        state['status']='complete'
        atomic_json(out/'state.json',state);write_report(state,out)
    except Exception as error:
        state.update(status='needs_attention',error=repr(error))
        atomic_json(out/'state.json',state)
        raise
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',type=Path)
    print(run_suite(parser.parse_args().resume))
