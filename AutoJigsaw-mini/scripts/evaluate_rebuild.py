"""Compare frozen E3 with swap-only and joint local reassembly."""
from concurrent.futures import ProcessPoolExecutor
from evaluate_cycles import aggregate, write, out as previous
from evaluate_confidence import base, root, settings, methods, cost_tensor, measure, read, save, np
from autojigsaw.rebuild import rebuild

out = root/"runs/rebuild304"
stages = ("e3","swap","extended","e4")


def run(job):
    i,spec = job
    path = base/f"inputs/{i:04d}.json"
    source = read(path)
    prior = read(previous/f"paired/{i:04d}.json")
    assert source["spec"] == prior["spec"] == spec
    assert source["checkpoint"] == settings["checkpoint"]
    predictions = {}
    with np.load(path.with_suffix(".npz"),allow_pickle=False) as data:
        kinds = data["kinds"]
        for method in methods:
            table = cost_tensor(data["ids"],data[method],len(kinds))
            e3 = {k:prior["results"][method][k] for k in ("status","pieces")}
            e4 = rebuild(e3,kinds,table)
            extended = rebuild(e3,kinds,table,max_rounds=12)
            trace = e4["rebuild"]["moves"]
            assert extended["rebuild"]["moves"][:len(trace)] == trace
            predictions[method] = dict(e3=e3,swap=rebuild(e3,kinds,table,swaps_only=True),
                                       e4=e4,extended=extended)
        truth = {str(j):p.tolist() for j,p in enumerate(data["positions"])}
    rows = []
    for method,variants in predictions.items():
        info = variants["e4"]["rebuild"]
        row = dict(index=i,subset="dev48" if i<48 else "dev256",method=method,
                   source=spec["source"],grid=spec["grid"],seconds=info["seconds"],
                   regions=info["regions"],moves=len(info["moves"]),
                   extended_moves=len(variants["extended"]["rebuild"]["moves"]),
                   changed=variants["e4"]["pieces"]!=variants["e3"]["pieces"],
                   max_moved=max((len(m["cells"]) for m in info["moves"]),default=0))
        for stage,pred in variants.items():
            m = measure(pred,truth)
            assert pred["status"]=="ok" and m["valid_layout"]
            if stage=="e3":
                assert m==prior["results"][method]["metrics"]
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
                summary.append(dict(subset=subset,method=method,grid=g,**aggregate(group,stages,"e4")))
                if g=="all": print(subset,method,[(s,summary[-1][s+"_em"],summary[-1][s+"_pa"]) for s in stages])
    write("summary.csv",summary,summary[0].keys(),out)
    save(out/"summary.json",summary)
