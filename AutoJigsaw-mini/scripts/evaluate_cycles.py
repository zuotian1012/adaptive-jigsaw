"""Paired E1/E2/E3 evaluation on frozen GPU network scores and search proposals."""
from concurrent.futures import ProcessPoolExecutor
from statistics import mean, median
from evaluate_confidence import (base as cache, root, settings, methods, cost_tensor, measure,
                                 read, save, np)
from autojigsaw.cycles import refine_cycles
import csv

out = root/"runs/cycles304"
stages = ("e1","e2","veto","e3")


def run(job):
    i,spec = job
    path = cache/f"inputs/{i:04d}.json"
    source = read(path)
    previous = read(cache/f"paired/{i:04d}.json")
    assert source["spec"] == previous["spec"] == spec
    assert source["checkpoint"] == settings["checkpoint"]
    predictions = {}
    with np.load(path.with_suffix(".npz"),allow_pickle=False) as data:
        kinds = data["kinds"]
        for method in methods:
            table = cost_tensor(data["ids"],data[method],len(kinds))
            boards = [(f"search_{j}",b) for j,b in enumerate(data[method+"_boards"])]
            first = source["results"][method]
            old = previous["results"][method]
            assert old["e1"]["pieces"] == first["pieces"]
            second = {k:old["e2"][k] for k in ("status","pieces")}
            third = refine_cycles(first,second,kinds,table,boards)
            veto = second if third["cycle"]["e2_accepted"] else first
            predictions[method] = dict(e1=first,e2=second,veto=veto,e3=third)
        truth={str(j):p.tolist() for j,p in enumerate(data["positions"])}
    rows=[]
    for method,variants in predictions.items():
        info=variants["e3"]["cycle"]
        row=dict(index=i,subset="dev48" if i<48 else "dev256",method=method,source=spec["source"],
                 grid=spec["grid"],choice=info["choice"],seconds=info["seconds"],
                 e1_support=info["e1"]["support"],e2_support=info["e2"]["support"],
                 e3_support=info["selected"]["support"],changed=variants["e2"]["pieces"]!=variants["e3"]["pieces"])
        for stage,pred in variants.items():
            m=measure(pred,truth)
            assert pred["status"]=="ok" and m["valid_layout"]
            if stage in ("e1","e2"):
                assert m==previous["results"][method][stage]["metrics"]
            row[stage+"_em"]=int(m["strict_position_em"])
            row[stage+"_pa"]=m["strict_pa"]
            row[stage+"_aa"]=m["aa"]
            row[stage+"_correct"]=spec["grid"]**2-len(m["wrong_position_ids"])
            if stage=="e3":
                pred["metrics"]=m
        rows.append(row)
    save(out/f"paired/{i:04d}.json",dict(spec=spec,results={m:v["e3"] for m,v in predictions.items()}))
    return rows


def aggregate(rows, stages=stages, target="e3"):
    sources=sorted({r["source"] for r in rows})
    result=dict(n=len(rows),sources=len(sources),changed=sum(r["changed"] for r in rows),
                median_ms=median(r["seconds"] for r in rows)*1000)
    for stage in stages:
        for metric in ("em","pa","aa","correct"):
            k=stage+"_"+metric
            result[k]=(sum if metric in ("em","correct") else mean)(r[k] for r in rows)
    idx=np.random.default_rng(41017).integers(len(sources),size=(10000,len(sources)))
    for ref in stages:
        if ref==target:
            continue
        for metric in ("pa","em"):
            key=ref+"_"+metric
            result[key+"_wins"]=sum(r[target+"_"+metric]>r[key] for r in rows)
            result[key+"_losses"]=sum(r[target+"_"+metric]<r[key] for r in rows)
            delta=np.array([mean(r[target+"_"+metric]-r[key] for r in rows if r["source"]==s) for s in sources])
            result[key+"_delta_pp"]=100*delta.mean()
            result[key+"_lo"],result[key+"_hi"]=np.percentile(100*delta[idx].mean(1),[2.5,97.5])
    return result


def write(name,rows,fields,folder=out):
    with (folder/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    specs=read(root/"data/dev304.json")
    assert len(specs)==304 and specs==read(root/"data/dev48.json")+read(root/"data/dev256.json")
    assert len({(s["source"],s["grid"]) for s in specs})==304
    with ProcessPoolExecutor(3) as pool:
        rows=[r for pair in pool.map(run,enumerate(specs)) for r in pair]
    write("paired.csv",rows,rows[0].keys())
    write("changes.csv",[r for r in rows if r["changed"] or r["choice"]!="e1"],rows[0].keys())
    summary=[]
    for subset in ("dev304","dev256","dev48"):
        for method in methods:
            for g in ("all",4,8,12,16):
                group=[r for r in rows if (subset=="dev304" or r["subset"]==subset) and
                       r["method"]==method and (g=="all" or r["grid"]==g)]
                summary.append(dict(subset=subset,method=method,grid=g,**aggregate(group)))
                if g=="all": print(subset,method,[(s,summary[-1][s+"_em"],summary[-1][s+"_pa"]) for s in stages])
    write("summary.csv",summary,summary[0].keys())
    save(out/"summary.json",summary)
