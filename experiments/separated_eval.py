"""Score a disjoint final model or a frozen half-run on the same Zolver layouts."""
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import compare
import reobserve
from compare import np, torch, cv2, JigsawNetwork, predict, evaluate, save
from check import verify
from autojigsaw.data_stream import ExtractionError
from separated_data import ROOT, HERE, MINI, TRAIN, TEST, REV, freeze, folder, digest, read, require, write
from separated_half import HALF, TARGET, WARMUP

GRIDS = (4, 8, 16)
LABELS = dict(cnn='仅 CNN 接缝分数', fixed='CNN 固定融合', sum='CNN + 求和', mlp='CNN + MLP',
              transformer='CNN + Transformer', gate='门控 CNN', quick='快速拼接',
              controller='选择性复核', reobserve='复核 + 重看')
BASELINE = {4:(7365,450), 8:(19411,268), 16:(30558,90)}


def warm_path(row):
    return ROOT/'warmup'/f"{row['grid']}-{row['source']}"


def prepare_templates(train, test):
    blocked = {s['layout_sha256'] for s in test}
    bank, origins = {}, {}
    for row in train[:128]:
        g = row['grid']
        if g not in GRIDS or g in bank:
            continue
        path = warm_path(row)/'layout.png'
        sha = digest(path)
        require(sha not in blocked and sha == read(path.parent/'saved.json')[0], 'Bad template source')
        try:
            _, zones, origin = reobserve.cells(path, g)
            geo = reobserve.extract(path, g)
        except (ValueError, IndexError):
            continue
        kinds = geo['kinds']
        if any((kinds[:,s] == 2).sum() != g for s in range(4)):
            continue
        if any(set(kinds[:,s]) != {0,1,2} for s in range(4)):
            continue
        if np.abs(geo['lengths'] - np.median(geo['lengths'])).max() > 5:
            continue
        shapes = geo['curves'] - origin[:,None,None,:]
        def medians(values):
            return np.array([[np.median(values[kinds[:,s]==k,s],axis=0) for k in range(3)] for s in range(4)])
        bank[g] = (medians(zones) > .5, medians(shapes))
        origins[str(g)] = dict(**row, layout_sha256=sha)
    require(set(bank)==set(GRIDS),'Missing training templates')
    reobserve.templates = bank.__getitem__
    return origins


def export_snapshot(out, expected):
    """Pin the exact byte prefix referenced by the optimizer checkpoint, never the live tail."""
    checkpoint = out/'resume.pt'
    state = torch.load(checkpoint,map_location='cpu',weights_only=True)
    require(state['settings']==read(ROOT/'settings.json') and state['position']==expected+WARMUP
            and state['step']+state['failures']==state['position'] and state['optimizer']['state'],
            'Snapshot is not the selected resumable checkpoint')
    paths = (out/'updates.jsonl',out/'model.pt')
    if (out/'snapshot.json').exists():
        info = read(out/'snapshot.json')
        require(info['processed']==expected and info['resume']==digest(checkpoint) and
                info['ledger']==digest(paths[0]) and info['model']==digest(paths[1]),'Snapshot changed')
        return
    with (ROOT/'updates.jsonl').open('rb') as live:
        prefix = live.read(state['offset'])
    require(len(prefix)==state['offset'] and prefix.endswith(b'\n') and prefix.count(b'\n')==state['position'],
            'Ledger and snapshot have different lengths')
    tmp = out/'ledger.part'
    tmp.write_bytes(prefix)
    tmp.replace(paths[0])
    ledger = digest(paths[0])
    model = JigsawNetwork()
    model.load_state_dict(state['network_state'],strict=True)
    tmp = out/'model.part'
    torch.save(dict(settings=state['settings'],step=state['step'],network_state=state['network_state'],
                    initialization='random',model_id=model.model_id,ledger=ledger,processed=expected),tmp)
    tmp.replace(paths[1])
    write(out/'settings.json',state['settings'])
    write(out/'snapshot.json',dict(processed=expected,step=state['step'],failed=state['failures'],
          resume=digest(checkpoint),ledger=ledger,model=digest(paths[1]),offset=state['offset'],
          saved=datetime.now().isoformat(timespec='seconds')))


def audit(train, test, out=ROOT):
    state = torch.load(out/'model.pt',map_location='cpu',weights_only=True)
    cfg = read(ROOT/'settings.json')
    expected = dict(train=TRAIN,test=TEST,revision=REV,seed=41017,initialization='random',
                    checkpoint_selection='last',warmup_count=128,warmup_epochs=6,static_epochs=2,
                    full_passes=1,driver=digest(HERE/'separated_train.py'),data_driver=digest(HERE/'separated_data.py'),
                    network=digest(MINI/'autojigsaw/network.py'),loss=digest(MINI/'autojigsaw/objectives.py'))
    require(cfg==state['settings'] and all(cfg[k]==v for k,v in expected.items()),'Unexpected training settings')
    if out!=ROOT:
        require(state['processed']==len(train),'Incorrect snapshot prefix')
    ledger = out/'updates.jsonl'
    require(digest(ledger)==state['ledger'],'Training ledger changed')
    blocked = {s['layout_sha256'] for s in test}
    warm = [int(n) for epoch in range(6) for n in np.random.default_rng(cfg['seed']+epoch).permutation(128)]
    plan = warm + list(range(len(train)))
    updates = 0
    with ledger.open('rb') as raw:
        for pos,(idx,line) in enumerate(zip(plan,raw,strict=True)):
            row = json.loads(line)
            require(row['position']==pos and row['train_index']==idx and row['layout_sha256'] not in blocked
                    and all(row[k]==v for k,v in train[idx].items()),f'Training input mismatch at {pos}')
            if idx < 128:
                require(read(warm_path(train[idx])/'saved.json')==[row['layout_sha256'],row['target_sha256']],
                        'Warmup data changed')
            if 'extraction_error' not in row:
                updates += 1
                require(row['step']==updates and np.isfinite(row['loss']),'Invalid training step')
    require(state['step']==updates and updates>0,'Checkpoint incomplete')
    return state


def cnn_only(model, path, grid):
    features, geometry = compare.extract_layout(path,grid)
    costs = model.score_static(features).costs[:,2] * model.logtemp.clamp(-1,5).exp()
    answer, _, _ = compare.static_search(geometry,costs.numpy())
    pieces = answer['pieces']
    if pieces:
        top, left = (min(p[k] for p in pieces) for k in ('row','col'))
        pieces = [dict(p,row=int(p['row']-top),col=int(p['col']-left)) for p in pieces]
    return dict(status=answer['status'],pieces=pieces,error=answer.get('error'))


def run_one(model, spec, source, target, run_id):
    grid = spec['grid']
    path = source/'layout.png'
    require(digest(path)==spec['layout_sha256'],path)
    if not target.exists():
        start = time.perf_counter()
        try:
            record = predict(model,path,grid)
        except ExtractionError as exc:
            record = dict(predictions={m:dict(status='extraction_failed',pieces=[],error=str(exc)) for m in LABELS},
                          trace=dict(actions=['error']),seconds={})
        if 'cnn' not in record['predictions']:
            tick = time.perf_counter()
            try:
                record['predictions']['cnn'] = cnn_only(model,path,grid)
            except (ValueError, IndexError, RuntimeError) as exc:
                record['predictions']['cnn'] = dict(status='solve_failed',pieces=[],error=str(exc))
            record['seconds']['cnn'] = time.perf_counter()-tick
        try:
            extra = reobserve.infer(model,path,grid,record)
            record['predictions']['reobserve'] = extra.pop('prediction')
            record['revisit'] = extra
        except (ValueError, IndexError, RuntimeError) as exc:
            record['predictions']['reobserve'] = record['predictions']['controller']
            record['revisit'] = dict(error=str(exc))
        record.update(spec=spec,run_id=run_id,total_seconds=time.perf_counter()-start)
        save(target,record)
    record = read(target)
    require(record['spec']==spec and record['run_id']==run_id and set(record['predictions'])==set(LABELS),target)
    scores = evaluate(spec,source,record)
    truth = read(source/'ground_truth.json')['id_to_position']
    for method,answer in record['predictions'].items():
        require(verify(answer,truth,grid)==scores[method],(target,method))
    if 'scores' in record:
        require(record['scores']==scores,'Saved scores inconsistent')
    else:
        record['scores'] = scores
        save(target,record)
    return scores,record['total_seconds']


def setup_worker(weights,origins):
    global worker_model
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(41017)
    compare.METHODS[:] = list(LABELS)
    require(prepare_templates(*freeze())==origins,'Worker template mismatch')
    worker_model = JigsawNetwork().eval()
    worker_model.load_state_dict(weights,strict=True)


@torch.inference_mode()
def execute(job):
    return run_one(worker_model,*job)


def pool_for(model,origins):
    return ProcessPoolExecutor(max_workers=2,initializer=setup_worker,initargs=(model.state_dict(),origins))


def smoke(model,train,origins):
    with TemporaryDirectory() as tmp:
        jobs = []
        for row in train[:4]:
            g = row['grid']
            if g not in GRIDS:
                continue
            src = warm_path(row)
            spec = dict(**row,layout_sha256=digest(src/'layout.png'),ground_truth_sha256=digest(src/'ground_truth.json'))
            reobserve.reconstruct(src/'layout.png',g)
            target = Path(tmp)/f'{g}.json'
            jobs.append((spec,src,target,'smoke'))
        with pool_for(model,origins) as pool:
            for job,output in zip(jobs,pool.map(execute,jobs),strict=True):
                scores,elapsed = output
                require(run_one(model,*job)==output,'Resume mismatch')
                result = read(job[2])
                print('train smoke',job[0]['grid'],len(scores),round(elapsed,2),
                      {k:v['error'] for k,v in result['predictions'].items() if v.get('error')},flush=True)


def summarize(results,root=ROOT):
    done = sum(map(len,results.values()))
    tag = '隔离训练后的同题评测' if root==ROOT else '半量快照同题评测'
    weights = '从头训练的末次权重' if root==ROOT else f'处理 {TARGET:,} 道主训练题后的快照权重'
    rows = [f'# {tag}（{done}/1500）','',
            '按尺寸分别计分。每组满 500 题才展示成绩。Zolver 为仓库发布值。',
            '位置准确率按全部碎片计算，整图要求每个碎片的位置正确。失败计零。',
            f'各神经方案共用同一份{weights}。仅 CNN 指候选接缝只用 CNN 分数，搜索仍有几何约束。',
            '本轮按源图隔离。部分测试题曾用于历史方案分析。','']
    info = dict(updated=datetime.now().isoformat(timespec='seconds'),completed=done,
                counts={g:len(r) for g,r in results.items()},grids={})
    for g,records in results.items():
        if len(records)!=500:
            continue
        rows += [f'## {g}×{g}', '', '| 方法 | 位置正确 | 位置准确率 | 整图正确 | 整图准确率 |',
                 '|---|---:|---:|---:|---:|']
        total = 500*g*g
        group = {}
        for method,name in [('baseline','Zolver'),*LABELS.items()]:
            if method=='baseline':
                hits,exact = BASELINE[g]
            else:
                hits = sum(r[method]['hits'] for r in records)
                exact = sum(int(r[method]['em']) for r in records)
            group[method] = dict(hits=hits,exact=exact,pa=hits/total,em=exact/500)
            rows.append(f'| {name} | {hits}/{total} | {hits/total:.2%} | {exact}/500 | {exact/500:.2%} |')
        info['grids'][g] = group
        rows.append('')
        wins = sum(r['reobserve']['em'] and not r['gate']['em'] for r in records)
        losses = sum(r['gate']['em'] and not r['reobserve']['em'] for r in records)
        rows += [f'与门控 CNN 相比，复核加重看多拼对 {wins} 题，另有 {losses} 题从对变错。','']
        if g==16:
            from scipy.stats import binomtest
            p = binomtest(wins,wins+losses).pvalue if wins+losses else 1.
            rows += [f'16×16 整图的双侧精确 McNemar 检验 p = {p:.5g}。','']
            info['paired_16'] = dict(wins=wins,losses=losses,p_value=p)
    write(root/'scores.md','\n'.join(rows))
    write(root/'scores.json',info)


def evaluate_all(model,test,origins,ledger,root=ROOT):
    import msvcrt
    out = root/'predictions'
    out.mkdir(exist_ok=True)
    cfg = out/'settings.json'
    scripts = [Path(__file__),HERE/'compare.py',HERE/'reason.py',HERE/'reobserve.py',HERE/'check.py',
               MINI/'autojigsaw/assembly.py',MINI/'autojigsaw/data_stream.py',Path(compare.metrics.__file__)]
    config = dict(checkpoint=digest(root/'model.pt'),ledger=ledger,test=TEST,templates=origins,
                  methods=list(LABELS),workers=2,python=sys.version,torch=str(torch.__version__),
                  numpy=np.__version__,opencv=cv2.__version__,scripts={p.name:digest(p) for p in scripts})
    with (root/'eval.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if cfg.exists():
            require(config==read(cfg),'Evaluation inputs changed')
        else:
            write(cfg,config)
        run_id = digest(cfg)
        results = {g:[] for g in GRIDS}
        if not (root/'scores.json').exists():
            summarize(results,root)
        jobs = [(s,folder(s),out/f"{s['grid']}-{s['source']}.json",run_id) for s in test]
        with pool_for(model,origins) as pool:
            for i,(scores,elapsed) in enumerate(pool.map(execute,jobs),1):
                spec,_,target,_ = jobs[i-1]
                results[spec['grid']].append(scores)
                if i==1 or i%10==0:
                    summarize(results,root)
                print('verified',i,target.name,round(elapsed,2),flush=True)
        require(all(len(r)==500 for r in results.values()),'Incomplete test')


@torch.inference_mode()
def main():
    require(__debug__,'Run without -O so ground truth checks are enabled')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(41017)
    compare.METHODS[:] = list(LABELS)
    train,test = freeze()
    origins = prepare_templates(train,test)
    model = JigsawNetwork().eval()
    if sys.argv[1:]==['--smoke']:
        smoke(model,train,origins)
        return
    require(sys.argv[1:] in ([],['--half']),'Expected no arguments, --half or --smoke')
    root = ROOT
    if sys.argv[1:]==['--half']:
        root = HALF
        export_snapshot(root,TARGET)
        train = train[:TARGET]
    state = audit(train,test,root)
    model.load_state_dict(state['network_state'],strict=True)
    evaluate_all(model,test,origins,state['ledger'],root)


if __name__=='__main__':
    main()
