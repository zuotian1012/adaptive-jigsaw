"""Replay E1 tables for the extra-search control and E2. No second model call."""
from pathlib import Path
from statistics import mean, median
from concurrent.futures import ProcessPoolExecutor
import csv
import os
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
os.environ.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
from scripts.evaluate_system import measure,read,save,np
from autojigsaw.assembly import cost_tensor
from autojigsaw.reciprocal import refine

base=root/"runs/confidence304"
settings=read(base/"settings.json")
methods=("gate","fixed")
stages=("e1","control","e2")


def run(job):
    i,spec=job
    src=base/f"inputs/{i:04d}.json"
    record=read(src)
    assert record["spec"]==spec and record["checkpoint"]==settings["checkpoint"]
    assert record["device"].split(":")[0]==settings["device"]
    results={}
    with np.load(src.with_suffix(".npz"),allow_pickle=False) as arrays:
        kinds=arrays["kinds"]
        for method in methods:
            table=cost_tensor(arrays["ids"],arrays[method],len(kinds))
            candidates=[(f"search_{j}",b) for j,b in enumerate(arrays[method+"_boards"])]
            first=record["results"][method]
            results[method]={"e1":first,
                "control":refine(first,kinds,table,candidates,use_confidence=False),
                "e2":refine(first,kinds,table,candidates)}
        truth={str(j):p.tolist() for j,p in enumerate(arrays["positions"])}
    rows=[]
    for method,outputs in results.items():
        row=dict(index=i,subset="dev48" if i<48 else "dev256",method=method,source=spec["source"],
                 grid=spec["grid"],neural_seconds=record["neural_seconds"],
                 search_seconds=outputs["e1"]["assembly_seconds"])
        for stage,p in outputs.items():
            m=measure(p,truth)
            assert p["status"]=="ok" and m["valid_layout"]
            p["metrics"]=m
            row[stage+"_pa"]=m["strict_pa"]
            row[stage+"_em"]=int(m["strict_position_em"])
            row[stage+"_aa"]=m["aa"]
            row[stage+"_correct"]=spec["grid"]**2-len(m["wrong_position_ids"])
            if stage!="e1":
                row[stage+"_choice"]=p["reciprocal"]["choice"]
                row[stage+"_seconds"]=p["reciprocal"]["seconds"]
        row["mutual_pairs"]=outputs["e2"]["reciprocal"]["mutual_pairs"]
        row["support_delta"]=outputs["e2"]["reciprocal"]["support_after"]-outputs["e2"]["reciprocal"]["support_before"]
        rows.append(row)
    save(base/f"paired/{i:04d}.json",dict(spec=spec,results=results))
    return rows


def aggregate(rows):
    sources=sorted({r["source"] for r in rows})
    result=dict(n=len(rows),sources=len(sources))
    for stage in stages:
        for metric in ("em","pa","aa","correct"):
            k=stage+"_"+metric
            result[k]=(sum if metric in ("em","correct") else mean)(r[k] for r in rows)
    for k in ("neural","search","control","e2"):
        result[k+"_median_ms"]=median(r[k+"_seconds"] for r in rows)*1000
    rng=np.random.default_rng(41017)
    idx=rng.integers(len(sources),size=(10000,len(sources)))
    for ref in ("e1","control"):
        result[ref+"_wins"]=sum(r["e2_pa"]>r[ref+"_pa"] for r in rows)
        result[ref+"_losses"]=sum(r["e2_pa"]<r[ref+"_pa"] for r in rows)
        for metric in ("pa","em"):
            delta=np.array([mean(r["e2_"+metric]-r[ref+"_"+metric] for r in rows if r["source"]==s)
                            for s in sources])
            result[ref+"_"+metric+"_delta_pp"]=100*delta.mean()
            lo,hi=np.percentile(100*delta[idx].mean(1),[2.5,97.5])
            result[ref+"_"+metric+"_lo"]=lo
            result[ref+"_"+metric+"_hi"]=hi
    return result


def write(name,rows,keys):
    with (base/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    specs=read(root/"data/dev304.json")
    assert len(specs)==304 and len({x["source"] for x in specs})==76
    with ProcessPoolExecutor(3) as pool:
        rows=[row for pair in pool.map(run,enumerate(specs)) for row in pair]
    write("paired.csv",rows,rows[0].keys())
    write("changes.csv",[r for r in rows if r["e2_choice"]!="e1" or r["control_choice"]!="e1"],rows[0].keys())
    summary=[]
    for subset in ("dev304","dev256","dev48"):
        for method in methods:
            for g in ("all",4,8,12,16):
                group=[r for r in rows if (subset=="dev304" or r["subset"]==subset) and
                       r["method"]==method and (g=="all" or r["grid"]==g)]
                summary.append(dict(subset=subset,method=method,grid=g,**aggregate(group)))
                if g=="all": print(summary[-1])
    write("summary.csv",summary,summary[0].keys())
    save(base/"summary.json",summary)
