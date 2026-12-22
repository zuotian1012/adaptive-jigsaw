"""Run from pipeline root. Optional arguments: 10=path/to/result_folder etc."""
from pathlib import Path
from review_policy import review_order
import csv, json, sys, statistics, hashlib
import numpy as np

root = Path(__file__).resolve().parent
ref = root/'reference/half'
out = root/'study'
out.mkdir(exist_ok=True)

def read(p):
    return json.loads(p.read_bytes())

def rows(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def save(name, data):
    with (out/name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

def key(r):
    return r['grid']+'-'+r['source']

def em(r, name):
    return int(int(r[name]) == int(r['n']))

def scales(args):
    paths = {50:ref}
    for arg in args:
        size, path = arg.split('=',1)
        p = Path(path).resolve()
        if p.is_file() and p.suffix=='.pt':
            import subprocess
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            subprocess.run([sys.executable,'pipeline.py','--run','--weight',str(p)],cwd=root,check=True)
            p = root/'reasoning_1220'/('half' if digest==read(ref/'protocol.json')['digest'] else digest[:16])
            if read(p/'protocol.json')['digest'] != digest:
                raise ValueError('Checkpoint mismatch')
        paths[int(size)] = p
    ids = {key(r) for r in rows(ref/'test_final.csv')}
    manifest = read(root/'final_1217/experiments/separated/verified.json')['test']
    table, seen = [], set()
    for size,p in sorted(paths.items()):
        protocol = read(p/'protocol.json')
        data = rows(p/'test_final.csv')
        if protocol['test'] != manifest or len(data)!=1500 or {key(r) for r in data}!=ids:
            raise ValueError(f'Wrong evaluation set: {p}')
        if protocol['digest'] in seen:
            raise ValueError('Duplicate checkpoint across training scales')
        seen.add(protocol['digest'])
        for grid in ('all','4','8','16'):
            a = [r for r in data if grid=='all' or r['grid']==grid]
            for method in ('fast','gate_undo','mix_quick','mix_undo','joint_undo'):
                d = [em(r,method)-em(r,'fast') for r in a]
                errors = sum(1-em(r,'fast') for r in a)
                table.append(dict(train_pct=size,grid=grid,method=method,n=len(a),
                    exact=len(a)-errors+sum(d),EM_pct=round(100*(len(a)-errors+sum(d))/len(a),4),
                    PA_pct=round(100*sum(int(r[method]) for r in a)/sum(int(r['n']) for r in a),4),
                    gain_pp=round(100*sum(d)/len(a),4),rescued=d.count(1),lost=d.count(-1),
                    net_recovery_pct=round(100*sum(d)/errors,4) if errors else '',
                    sha256=protocol['digest']))
    save('scales.csv',table)
    print('Missing scales:',sorted({1,10,25,50,100}-paths.keys()))

def replay(split):
    data = rows(ref/f'{split}_final.csv')
    saved = read(ref/f'{split}_rankings.json')
    order = saved['orders']
    scores = saved['independent_scores']
    pool = {key(r):r for r in data if int(r['trigger'])}
    n = len(pool)
    assert all(set(v)==set(pool) and len(v)==n for v in order.values())
    base = sum(em(r,'fast') for r in data)
    delta = {k:em(r,'joint_undo')-em(r,'fast') for k,r in pool.items()}
    assert base+sum(delta.values())==sum(em(r,'joint_undo') for r in data)
    rank = {m:{k:i for i,k in enumerate(v)} for m,v in order.items()}
    invalid = [k for k in order['benefit'] if not int(pool[k]['valid'])]
    # Fill incomplete boards first. Gradually shift from benefit to risk within each group.
    def dynamic(q):
        return sorted(pool,key=lambda k:(int(pool[k]['valid']),
            (1-q)*rank['benefit'][k]+q*rank['risk'][k],k))
    policies = {m:order[m] for m in ('conflict','risk','benefit','hybrid')}
    bscore={k:scores[k][-1] for k in pool}
    assert review_order(pool,bscore,'count',order['hybrid'])==order['hybrid']
    policies['grid_hybrid']=review_order(pool,bscore,'time',order['hybrid'])
    assert policies['grid_hybrid']==sorted(order['hybrid'],key=lambda k:int(pool[k]['grid']))
    if split=='test':
        profile = {r['id']:r for r in rows(ref/'profile.csv')}
        cost = {k:max(0,float(profile[k]['full_including_initial_ms'])-float(profile[k]['initial_ms'])) for k in pool}
        # Five-fold out-of-fold median by grid. No outcome used for timing estimates.
        fold = {k:int(hashlib.sha256(r['source'].encode()).hexdigest(),16)%5 for k,r in pool.items()}
        est = {k:statistics.median(cost[j] for j in pool if fold[j]!=fold[k]
               and pool[j]['grid']==pool[k]['grid']) for k in pool}
        policies['cost'] = sorted(pool,key=lambda k:-scores[k][-1]/est[k])
        for m in ('benefit','conflict'):
            policies['grid_'+m] = sorted(order[m],key=lambda k:int(pool[k]['grid']))
        policies['tier_cost'] = sorted(pool,key=lambda k:(int(pool[k]['valid']),-scores[k][-1]/est[k]))
    def result(ids):
        return base+sum(delta[k] for k in ids)
    table=[]
    for i in range(12):
        b=round(n*i/11)
        variants=dict(policies,dynamic=dynamic(i/11))
        table.append(dict(quota=b,random_expected=round(base+b*sum(delta.values())/n,3),
            **{m:result(v[:b]) for m,v in variants.items()}))
    save(split+'_quota.csv',table)
    for r in read(ref/f'{split}_policy.json')['runs']:
        for m in ('risk','benefit','conflict','hybrid'):
            assert result(order[m][:r['reviewed']])==r[m]
    print(split,base,n,len(invalid),table[3],table[6])
    if split!='test':
        return
    timed=[]
    for pct in (5,10,25,50,75,100):
        for m,v in dict(policies,dynamic=dynamic(pct/100)).items():
            # Stop at the last completed review. Actual elapsed times are for replay only.
            used=0
            selected=[]
            for k in v:
                if used+cost[k]>sum(cost.values())*pct/100+1e-6:
                    break
                used+=cost[k]
                selected.append(k)
            if pct>=25 and m in order:
                assert result(selected)==read(ref/'budget_profile.json')['by_time'][str(pct/100)][m][1]
            timed.append(dict(budget_pct=pct,method=m,reviews=len(selected),
                              extra_seconds=round(used/1000,3),exact=result(selected)))
    save('time.csv',timed)
    print([r for r in timed if r['budget_pct']==25])

if __name__=='__main__':
    scales(sys.argv[1:])
    for s in ('dev','panel','test'):
        replay(s)

