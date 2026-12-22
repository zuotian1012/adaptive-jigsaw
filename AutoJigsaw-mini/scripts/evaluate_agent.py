"""Frozen E4 vs single-step, descending-only and exploratory E5."""
from concurrent.futures import ProcessPoolExecutor
from evaluate_cycles import aggregate, write
from evaluate_confidence import base, root, settings, methods, cost_tensor, measure, read, save, np
from autojigsaw.planner import plan

out = root/"runs/agent304"
stages = ("e4","single","descending","e5")


def run(job):
    i,spec = job
    path = base/f"inputs/{i:04d}.json"
    source = read(path)
    prior = read(root/f"runs/rebuild304/paired/{i:04d}.json")
    assert source["spec"] == prior["spec"] == spec
    assert source["checkpoint"] == settings["checkpoint"]
    predictions = {}
    with np.load(path.with_suffix(".npz"),allow_pickle=False) as data:
        kinds = data["kinds"]
        for method in methods:
            table = cost_tensor(data["ids"],data[method],len(kinds))
            e4 = {k:prior["results"][method]["e4"][k] for k in ("status","pieces")}
            predictions[method] = dict(e4=e4,single=plan(e4,kinds,table,depth=1),
                                       descending=plan(e4,kinds,table,allow_uphill=False),
                                       e5=plan(e4,kinds,table))
        truth = {str(j):p.tolist() for j,p in enumerate(data["positions"])}
    rows = []
    for method,variants in predictions.items():
        info = variants["e5"]["agent"]
        row = dict(index=i,subset="dev48" if i<48 else "dev256",method=method,
                   source=spec["source"],grid=spec["grid"],seconds=info["seconds"],
                   visited=info["visited"],moves=len(info["moves"]),steps=len(info["steps"]),
                   uphill=sum(m["uphill"] for m in info["moves"]),rolled_back=info["rolled_back"],
                   changed=variants["e5"]["pieces"]!=variants["e4"]["pieces"])
        for stage,pred in variants.items():
            m = measure(pred,truth)
            assert pred["status"]=="ok" and m["valid_layout"]
            if stage=="e4":
                assert m==prior["results"][method]["e4"]["metrics"]
            pred["metrics"] = m
            row[stage+"_em"] = int(m["strict_position_em"])
            row[stage+"_pa"] = m["strict_pa"]
            row[stage+"_aa"] = m["aa"]
            row[stage+"_correct"] = spec["grid"]**2-len(m["wrong_position_ids"])
        rows.append(row)
    save(out/f"paired/{i:04d}.json",dict(spec=spec,results=predictions))
    return rows


if __name__=="__main__":
    specs=read(root/"data/dev304.json")
    assert len(specs)==304 and specs==read(root/"data/dev48.json")+read(root/"data/dev256.json")
    assert len({(s["source"],s["grid"]) for s in specs})==304
    with ProcessPoolExecutor(3) as pool:
        rows=[r for pair in pool.map(run,enumerate(specs)) for r in pair]
    write("paired.csv",rows,rows[0].keys(),out)
    write("changes.csv",[r for r in rows if r["changed"]],rows[0].keys(),out)
    summary=[]
    for subset in ("dev304","dev256","dev48"):
        for method in methods:
            for g in ("all",4,8,12,16):
                group=[r for r in rows if (subset=="dev304" or r["subset"]==subset) and
                       r["method"]==method and (g=="all" or r["grid"]==g)]
                summary.append(dict(subset=subset,method=method,grid=g,**aggregate(group,stages,"e5")))
                if g=="all": print(subset,method,[(s,summary[-1][s+"_em"],summary[-1][s+"_pa"]) for s in stages])
    write("summary.csv",summary,summary[0].keys(),out)
    save(out/"summary.json",summary)
