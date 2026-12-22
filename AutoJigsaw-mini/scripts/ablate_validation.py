"""Evaluate the complete validation split from paired, frozen search results."""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
os.environ.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
from scripts.evaluate_system import read, save, measure, np
from autojigsaw.assembly import cost_tensor
from autojigsaw.reciprocal import refine
from autojigsaw.cycles import refine_cycles
from autojigsaw.rebuild import rebuild
from autojigsaw.planner import plan

base = root/"runs/ablation1000"
arms = "0 1 control 12 13 14 15 123 124 125 134 135 145 1234 1235 1245 1345 12345".split()


def predict(record, data, method):
    if record.get("status")=="extraction_failed":
        return dict.fromkeys(arms,dict(status="extraction_failed",pieces=[]))
    if record["results"][method]["status"]!="ok":
        return dict.fromkeys(arms,record["results"][method])
    kinds = data["kinds"]
    table = cost_tensor(data["ids"],data[method],len(kinds))
    candidates = [(f"search_{j}",b) for j,b in enumerate(data[method+"_boards"])]
    first = record["results"][method]
    results = {"0":record["raw"][method], "1":first,
               "control":refine(first,kinds,table,candidates,use_confidence=False)}
    # Each key lists enabled modules. Keep E1 for all permutation-based solvers.
    results["12"] = refine(first,kinds,table,candidates)
    for prefix in ("1","12"):
        results[prefix+"3"] = refine_cycles(first,results[prefix],kinds,table,candidates,
                                            use_mutual="2" in prefix)
    for prefix in ("1","12","13","123"):
        flags = dict(use_mutual="2" in prefix,use_cycles="3" in prefix)
        start = results[prefix]
        rebuilt = rebuild(start,kinds,table,**flags)
        results[prefix+"4"] = rebuilt
        direct = plan(start,kinds,table,**flags)
        results[prefix+"5"] = direct
        results[prefix+"45"] = (direct if rebuilt["pieces"]==start["pieces"]
                                else plan(rebuilt,kinds,table,**flags))
    assert len(results)==18
    return results


def run(job):
    i,spec,config = job
    path = base/f"inputs/{i:04d}.json"
    record = read(path)
    assert record["spec"]==spec and record["checkpoint"]==config["checkpoint"]
    assert spec.get("layout_sha256",record["layout_sha256"])==record["layout_sha256"]
    if record.get("status")=="extraction_failed":
        predictions = {m:predict(record,None,m) for m in ("gate","fixed")}
    else:
        assert record["device"].split(":")[0]==config["device"]
        with np.load(path.with_suffix(".npz"),allow_pickle=False) as data:
            predictions = {m:predict(record,data,m) for m in ("gate","fixed")}
            truth = {str(j):p.tolist() for j,p in enumerate(data["positions"])}
    rows = []
    boards = {}
    for method,variants in predictions.items():
        seen = {}
        for name,pred in variants.items():
            failed = pred["status"]!="ok"
            coords = tuple((p["row"],p["col"]) for p in sorted(pred["pieces"], key=lambda p:int(p["piece_id"])))
            if coords not in seen:
                key = method+"_"+name
                boards[key] = coords
                seen[coords] = key,None if failed else measure(pred,truth)
            key,metrics = seen[coords]
            assert failed or name=="0" or metrics["valid_layout"]
            rows.append(dict(index=i,source=spec["source"],grid=spec["grid"],
                subset="dev304" if i<304 else "test96" if i<400 else "holdout600",
                method=method,arm=name,board=key,status=pred["status"],
                em=0 if failed else int(metrics["strict_position_em"]),
                pa=0 if failed else metrics["strict_pa"],aa=0 if failed else metrics["aa"],
                valid=0 if failed else int(metrics["valid_layout"]),
                correct=0 if failed else len(truth)-len(metrics["wrong_position_ids"])))
    save(base/f"paired/{i:04d}.json",dict(spec=spec,layout=record["layout_sha256"],
         target=record["target_sha256"],checkpoint=config["checkpoint"],boards=boards,rows=rows))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch",action="store_true",help="Process new inputs while search runs")
    args = parser.parse_args()
    specs = read(base/"manifest.json")
    settings = read(base/"settings.json")
    assert specs == sum((read(root/f"data/{name}.json") for name in ("dev304","test96","holdout600")),[])
    assert len(specs)==1000
    pending = {i for i in range(len(specs)) if not (base/f"paired/{i:04d}.json").exists()}
    with ProcessPoolExecutor(2) as pool:
        while pending:
            ready = sorted(i for i in pending if (base/f"inputs/{i:04d}.json").exists())
            if ready:
                for i,_ in zip(ready,pool.map(run,[(i,specs[i],settings) for i in ready])):
                    pending.remove(i)
                    if len(pending)%50==0:
                        print("Scored",len(specs)-len(pending),flush=True)
            elif args.watch:
                time.sleep(5)
            else:
                raise SystemExit(f"Missing inputs: {sorted(pending)}")
