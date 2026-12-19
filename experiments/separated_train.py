"""Train from scratch with no Zolver test source in any training phase."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from concurrent.futures import ProcessPoolExecutor
from collections import deque
from datetime import datetime
from pathlib import Path
import json
import time
import subprocess
import sys
import traceback
from separated_data import ROOT,TRAIN,TEST,REV,HERE,MINI,freeze,observation,write,read,digest,require

SEED = 41017


def stream(rows,workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = deque()
        for spec in rows:
            tasks.append(pool.submit(observation,spec))
            if len(tasks)>=workers*2:
                yield tasks.popleft().result()
        while tasks:
            yield tasks.popleft().result()


def train():
    from compare import torch,np,JigsawNetwork
    from autojigsaw.objectives import puzzle_loss
    import msvcrt
    global lock
    lock = (ROOT/'train.lock').open('a+b')
    lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    specs,test = freeze()
    require(read(ROOT/'verified.json')['test']==TEST,'Verify Zolver data first')
    test_hashes = {row['layout_sha256'] for row in test}
    require(torch.cuda.is_available(),'CUDA unavailable')
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    net = JigsawNetwork().cuda()
    optimizer = torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.0001)
    settings = dict(train=TRAIN,test=TEST,seed=SEED,revision=REV,initialization='random',
                    torch=str(torch.__version__),device=torch.cuda.get_device_name(),warmup_count=128,
                    warmup_epochs=6,static_epochs=2,full_passes=1,checkpoint_selection='last',
                    driver=digest(Path(__file__)),data_driver=digest(HERE/'separated_data.py'),
                    network=digest(MINI/'autojigsaw/network.py'),loss=digest(MINI/'autojigsaw/objectives.py'))
    config = ROOT/'settings.json'
    if config.exists():
        require(read(config)==settings,'Training configuration changed')
    write(config,settings)
    log = ROOT/'updates.jsonl'
    latest = ROOT/'resume.pt'
    position,step,offset,failures = 0,0,0,0
    if latest.exists():
        state = torch.load(latest,map_location='cpu',weights_only=True)
        require(state['settings']==settings,'Wrong checkpoint')
        net.load_state_dict(state['network_state'])
        optimizer.load_state_dict(state['optimizer'])
        position,step,offset,failures = (state[k] for k in ('position','step','offset','failures'))
        require(log.stat().st_size>=offset,'Training ledger missing')
    order = [int(i) for epoch in range(6) for i in np.random.default_rng(SEED+epoch).permutation(128)]
    plan = order + list(range(len(specs)))
    start = time.monotonic()
    initial = position
    warmup = {}
    with log.open('a+b') as history:
        history.truncate(offset)
        history.seek(offset)
        def status(phase):
            elapsed = time.monotonic()-start
            info = dict(phase=phase,pid=os.getpid(),updated=datetime.now().isoformat(timespec='seconds'),
                        warmup=min(position,768),full_processed=max(0,position-768),planned=len(specs),
                        updates=step,failed_inputs=failures,seconds=round(elapsed,2),
                        session_cases=position-initial,device=settings['device'])
            write(ROOT/'progress.json',info)
            print(info,flush=True)
        def checkpoint():
            history.flush()
            os.fsync(history.fileno())
            tmp = ROOT/'resume.part'
            torch.save(dict(settings=settings,position=position,step=step,offset=history.tell(),failures=failures,
                            network_state=net.state_dict(),optimizer=optimizer.state_dict()),tmp)
            tmp.replace(latest)
        def update(item,index):
            nonlocal position,step,failures
            sample,meta = item
            spec = specs[index]
            require(all(meta[k]==v for k,v in spec.items()) and meta['layout_sha256'] not in test_hashes,
                    f'Input mismatch or duplicated test layout at {index}')
            entry = dict(meta,position=position,train_index=index)
            if sample is None:
                failures += 1
                require(failures<=100+position*.01,'Unexpected number of extraction failures')
            else:
                optimizer.zero_grad(set_to_none=True)
                rng = np.random.default_rng(np.random.SeedSequence([SEED,step+1]))
                loss,_ = puzzle_loss(net,sample,rng,context_queries=0 if position<256 else 16)
                require(bool(torch.isfinite(loss)),'Nonfinite loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
                optimizer.step()
                step += 1
                entry.update(loss=loss.item(),step=step)
            history.write((json.dumps(entry)+'\n').encode())
            position += 1
            if position%64==0 or position==len(plan) or position==1:
                checkpoint()
            if position%16==0 or position==1:
                history.flush()
                status('warmup' if position<768 else 'training')
        status('starting')
        if position<896:
            unique = list(dict.fromkeys(plan[position:896]))
            it = stream([specs[i] for i in unique],4)
            for idx in plan[position:896]:
                if idx not in warmup:
                    warmup[idx] = next(it)
                update(warmup[idx],idx)
            it.close()
            warmup.clear()
        if position<len(plan):
            remaining = plan[position:]
            for idx,item in zip(remaining,stream([specs[i] for i in remaining],6),strict=True):
                update(item,idx)
        require(position==len(plan) and step+failures==position,'Training incomplete')
        checkpoint()
        tmp = ROOT/'model.part'
        torch.save(dict(settings=settings,step=step,network_state=net.cpu().state_dict(),
                        ledger=digest(log),initialization='random',model_id=net.model_id),tmp)
        tmp.replace(ROOT/'model.pt')
        status('trained')


if __name__=='__main__':
    try:
        train()
        subprocess.run([str(MINI/'.venv/Scripts/python.exe'),'-u',str(HERE/'separated_eval.py')],check=True)
    except Exception:
        write(ROOT/'interruption.txt',traceback.format_exc())
        raise
