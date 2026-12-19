"""Keep a bounded window of original inputs ahead of the frozen training stream."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime
import time
from separated_data import ROOT, freeze, read, cache, digest


def location(row):
    return ROOT/'warmup'/f"{row['grid']}-{row['source']}"


def prepare(row):
    path = location(row)
    if (path/'saved.json').exists():
        return False
    cache(row)
    return True


def retire(row):
    path = location(row)
    files = [path/'layout.png',path/'ground_truth.json']
    marker = path/'saved.json'
    if marker.exists() and read(marker)==[digest(f) for f in files]:
        marker.unlink()
        for f in files:
            f.unlink()
        if not any(path.iterdir()):
            path.rmdir()


def main():
    train,_ = freeze()
    created, pending = set(),{}
    cursor = max(128,read(ROOT/'progress.json')['full_processed']//64*64)
    total = 0
    print(datetime.now(),'buffer starts',cursor,flush=True)
    with ThreadPoolExecutor(12) as pool:
        while datetime.now()<datetime(2026,12,15,23,59):
            state = read(ROOT/'progress.json')
            done = state['full_processed']
            checkpoint = done//64*64
            for i in sorted(created):
                if i>=checkpoint-64 and state['phase']!='trained':
                    break
                retire(train[i])
                created.remove(i)
            if state['phase']=='trained' and not pending:
                break
            cursor = max(cursor,checkpoint)
            while len(pending)<24 and cursor<min(len(train),done+256):
                pending[pool.submit(prepare,train[cursor])] = cursor
                cursor += 1
            if not pending:
                time.sleep(2)
                continue
            for f in wait(pending,timeout=3,return_when=FIRST_COMPLETED).done:
                i = pending.pop(f)
                try:
                    if f.result():
                        created.add(i)
                        total += 1
                        if total%32==0:
                            print(datetime.now(),'buffered',total,'next',cursor,'trained',done,flush=True)
                except RuntimeError as exc:
                    print(datetime.now(),i,str(exc),flush=True)
                    if i>=checkpoint and state['phase']!='trained':
                        pending[pool.submit(prepare,train[i])] = i


if __name__=='__main__':
    main()
