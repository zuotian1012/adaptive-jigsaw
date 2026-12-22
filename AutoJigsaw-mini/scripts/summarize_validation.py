"""Validate all paired records and estimate uncertainty clustered by source."""
import csv
import json
from pathlib import Path
from statistics import mean
import numpy as np

root = Path(__file__).resolve().parents[1]
base = root / "runs/dev304"
methods = ["gate", "fixed"]
grids = [4,8,12,16]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(name, rows, fields=None):
    with (base/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=fields or rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def collect():
    config = read(base/"settings.json")
    sources = []
    for name, count in [("dev48",12),("dev256",64),("test96",24),("holdout600",150)]:
        specs = read(root/f"data/{name}.json")
        group = {s["source"] for s in specs}
        assert len(group)==count and len(specs)==4*count
        assert {(s["source"],s["grid"]) for s in specs}=={(x,g) for x in group for g in grids}
        assert all(s["split"]=="validation" for s in specs)
        sources.extend(group)
    assert len(set(sources))==250
    assert config["inputs"]==read(root/"data/dev304.json")==read(root/"data/dev48.json")+read(root/"data/dev256.json")
    assert config["checkpoint"]==read(root/"weights/SHA256.json")["chosen.pt"]
    rows = []
    for i,s in enumerate(config["inputs"]):
        item = read(base/f"{i:04d}.json")
        assert item["spec"]==s and item["checkpoint"]==config["checkpoint"] and item["revision"]==config["revision"]
        assert item["status"] in ("ok","extraction_failed")
        for method in methods:
            result = item.get("results",{}).get(method,{})
            row = dict(index=i,subset="dev48" if i<48 else "dev256",source=s["source"],grid=s["grid"],
                       method=method,layout_sha256=item.get("layout_sha256",""),target_sha256=item.get("target_sha256",""),
                       repaired=result.get("after",{}).get("layout_repaired",False))
            for stage in ("before","after"):
                pred = result.get(stage,{})
                ok = pred.get("status")=="ok"
                if item["status"]=="ok":
                    assert pred and "metrics" in pred
                m = pred.get("metrics",{})
                row["failed_"+stage]=int(not ok)
                row["invalid_"+stage]=int(ok and not m["valid_layout"])
                row["pa_"+stage]=m["strict_pa"] if ok else 0.
                row["aa_"+stage]=m["aa"] if ok else 0.
                row["em_"+stage]=int(ok and m["strict_position_em"])
                row["correct_"+stage]=round(row["pa_"+stage]*s["grid"]**2)
                if ok:
                    assert row["correct_"+stage]+len(m["wrong_position_ids"])==s["grid"]**2
            assert row["failed_before"]==row["failed_after"]
            assert row["invalid_before"]==int(row["repaired"]) and not row["invalid_after"]
            if not row["repaired"]:
                assert all(row[k+"_before"]==row[k+"_after"] for k in ("em","pa","aa"))
            rows.append(row)
    assert len(rows)==608
    return rows


def summarize(group):
    ids = sorted({r["source"] for r in group})
    result = dict(n=len(group),sources=len(ids),repaired=sum(r["repaired"] for r in group),
                  affected_sources=len({r["source"] for r in group if r["repaired"]}),
                  pa_up=sum(r["pa_after"]>r["pa_before"] for r in group),
                  pa_down=sum(r["pa_after"]<r["pa_before"] for r in group))
    for stage in ("before","after"):
        for k in ("invalid","failed","correct","em","pa","aa"):
            result[k+"_"+stage]=(mean if k in ("pa","aa") else sum)(r[k+"_"+stage] for r in group)
    rng = np.random.default_rng(41017)
    indices = rng.integers(len(ids),size=(10000,len(ids)))
    for k in ("pa","em","aa"):
        changes = np.array([mean(r[k+"_after"]-r[k+"_before"] for r in group if r["source"]==s) for s in ids])
        result[k+"_delta_pp"]=100*changes.mean()
        ci=np.percentile(100*changes[indices].mean(axis=1),[2.5,97.5])
        result[k+"_lo"],result[k+"_hi"]=ci
    return result


def main():
    rows=collect()
    write_csv("paired.csv",rows)
    write_csv("repairs.csv",[r for r in rows if r["repaired"]],rows[0].keys())
    summary=[]
    for subset in ("dev256","dev304","dev48"):
        for method in methods:
            for grid in ["all",*grids]:
                g=[r for r in rows if (subset=="dev304" or r["subset"]==subset) and r["method"]==method
                   and (grid=="all" or r["grid"]==grid)]
                summary.append(dict(subset=subset,method=method,grid=grid,**summarize(g)))
    write_csv("summary.csv",summary)
    (base/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    for r in summary:
        if r["grid"]=="all":
            print(r)


if __name__=="__main__":
    main()
