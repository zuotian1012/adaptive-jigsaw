"""Compare using the template on every input with invoking it only on conflict."""
from pathlib import Path
import time
from statistics import mean
from compare import (HERE, MINI, RAW, read, save, digest, JigsawNetwork, torch, cv2,
                     cost_tensor, deliberate, evaluate, METHODS)
from reobserve import reconstruct
from check import verify
from report import paired_p

OUT = HERE/'results'
RUN = OUT/'always-template'


def summarize():
    lines = ['# 轮廓重建消融','',
             '在另留验证的相同题目上，两个版本用同一 CNN、代价表构造方式和选择性搜索。固定重建版每题直接用训练图轮廓模板，按需重看版仅在原前端提取或求解存在冲突时追加重建。该消融是在查看部分验证成绩后追加的探索性对照。', '',
             '| 尺寸 | 同题数 | 原轮廓＋复核 | 固定重建＋复核 | 按需重看 | 按需相对固定多对 / 少对 | 双侧 p | 固定 / 按需平均秒 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    matched = 0
    for grid in (4,8,16):
        pairs = []
        for path in sorted(RUN.glob(f'validation-{grid}-*.json')):
            peer = OUT/'confirmation'/path.name
            if not peer.exists():
                continue
            fixed,selective = read(path),read(peer)
            assert fixed['spec']==selective['spec']
            if 'scores' in fixed and 'scores' in selective:
                pairs.append((fixed,selective))
        if not pairs:
            continue
        n = len(pairs)
        matched += n
        original = sum(b['scores']['controller']['em'] for a,b in pairs)
        fixed_em = [a['scores']['template']['em'] for a,b in pairs]
        selective_em = [b['scores']['reobserve']['em'] for a,b in pairs]
        wins = sum(y and not x for x,y in zip(fixed_em,selective_em))
        losses = sum(x and not y for x,y in zip(fixed_em,selective_em))
        p = f'{paired_p(wins,losses):.5g}' if n==94 else '—'
        before = mean(a['seconds'] for a,b in pairs)
        after = mean(b['seconds']['shared']+b['seconds']['reobserve'] for a,b in pairs)
        lines.append(f'| {grid}×{grid} | {n}/94 | {original} | {sum(fixed_em)} | {sum(selective_em)} | {wins} / {losses} | {p} | {before:.3f} / {after:.3f} |')
    lines.extend(['','固定重建与按需重看由不同进程计时，受到同期计算负载影响。两者同分时不能断言按需判断提高了准确率。所有计分保持原始碎片 ID 和朝向。'])
    tmp = OUT/'ablation.part'
    tmp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    tmp.replace(OUT/'ablation.md')
    return matched


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(41017)
    RUN.mkdir(exist_ok=True)
    checkpoint = MINI/'weights/chosen.pt'
    config = read(OUT/'confirmation/settings.json')
    assert config['model']['previous']['checkpoint']==digest(checkpoint)
    assert config['model']['driver']==digest(HERE/'reobserve.py')
    settings = dict(control=config,driver=digest(Path(__file__)))
    if (RUN/'settings.json').exists():
        assert read(RUN/'settings.json')==settings
    save(RUN/'settings.json',settings)
    model = JigsawNetwork()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['network_state'])
    model.eval()
    METHODS[:] = ['template']
    for index,spec in enumerate(read(HERE/'confirm282.json')):
        grid,source = spec['grid'],spec['source']
        folder = RAW/f'validation/grid_{grid}x{grid}'/source
        target = RUN/f'validation-{grid}-{source}.json'
        if target.exists():
            row = read(target)
            if 'scores' in row:
                continue
        else:
            layout = folder/'layout.png'
            assert digest(layout)==spec['layout_sha256']
            start = time.perf_counter()
            try:
                features,geom,changes = reconstruct(layout,grid)
                values = -model.score_static(features).scores['gate'].numpy()
                table = cost_tensor(geom['identities'],values,grid**2)
                _,answer,trace = deliberate(geom,values,table)
            except (ValueError,IndexError,KeyError,RuntimeError) as error:
                answer = dict(status='solve_failed',pieces=[])
                trace = dict(actions=['error'],error=str(error))
            elapsed = time.perf_counter()-start
            pieces = answer['pieces']
            if pieces:
                r = min(x['row'] for x in pieces)
                c = min(x['col'] for x in pieces)
                pieces = [dict(p,row=int(p['row']-r),col=int(p['col']-c)) for p in pieces]
            row = dict(spec=spec,predictions=dict(template=dict(status=answer['status'],pieces=pieces)),trace=trace,seconds=elapsed)
            save(target,row)
        row['scores'] = evaluate(spec,folder,row)
        assert verify(row['predictions']['template'],read(folder/'ground_truth.json')['id_to_position'],grid)==row['scores']['template']
        save(target,row)
        if (index+1)%10==0 or (index+1)%94==0:
            print(index+1,'matched',summarize(),flush=True)
    deadline = time.monotonic()+3600
    while summarize()!=282:
        if time.monotonic()>deadline:
            raise TimeoutError('Incomplete confirmation batch')
        time.sleep(45)


if __name__=='__main__':
    main()
