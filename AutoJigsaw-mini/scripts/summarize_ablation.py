"""Paired contrasts. Resample source photos, keeping all four resolutions together."""
import csv
import json
import os
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np

base = Path(__file__).resolve().parents[1]/"runs/ablation1000"
arms = "0 1 control 12 13 14 15 123 124 125 134 135 145 1234 1235 1245 1345 12345".split()
contrasts = [
    ("E1","0","1"),("E2","1","12"),("E3","12","123"),
    ("E4","123","1234"),("E5","1234","12345"),
    ("all","0","12345"),("after_E1","1","12345"),
    ("confidence","control","12"),("only_E3","1","13"),("only_E4","1","14"),("only_E5","1","15"),
    ("add_E2_last","1345","12345"),("add_E3_last","1245","12345"),
    ("add_E4_last","1235","12345")]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(name,rows):
    with (base/name).open("w",newline="",encoding="utf-8-sig") as dest:
        writer = csv.DictWriter(dest,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def collect():
    manifest = read(base/"manifest.json")
    config = read(base/"settings.json")
    assert len(manifest)==1000 and len({s["source"] for s in manifest})==250
    assert len({(s["source"],s["grid"]) for s in manifest})==1000
    rows = []
    for i,spec in enumerate(manifest):
        paired = read(base/f"paired/{i:04d}.json")
        cache = read(base/f"inputs/{i:04d}.json")
        assert spec==paired["spec"]==cache["spec"]
        assert paired["checkpoint"]==cache["checkpoint"]==config["checkpoint"]
        assert (paired["layout"],paired["target"])==(cache["layout_sha256"],cache["target_sha256"])
        assert len(paired["rows"])==36
        assert {(r["method"],r["arm"]) for r in paired["rows"]}=={
            (m,a) for m in ("gate","fixed") for a in arms}
        for r in paired["rows"]:
            assert (i,spec["source"],spec["grid"])==(r["index"],r["source"],r["grid"])
            r.setdefault("status","ok")
            assert r["valid"] or r["arm"]=="0" or r["status"]!="ok"
            assert abs(r["pa"]*r["grid"]**2-r["correct"])<1e-8
            assert r["em"]==int(r["pa"]==1 and r["valid"])
        rows.extend(paired["rows"])
    return rows


def summarize(rows):
    summary, comparisons = [],[]
    for subset in ("all","holdout600","dev304","test96"):
        for method in ("fixed","gate"):
            current = [r for r in rows if r["method"]==method and
                       (subset=="all" or r["subset"]==subset)]
            for grid in ("all",4,8,12,16):
                selected = [r for r in current if grid=="all" or r["grid"]==grid]
                values = {}
                for arm in arms:
                    group = sorted((r for r in selected if r["arm"]==arm),
                                   key=lambda r:(r["source"],r["grid"]))
                    info = dict(subset=subset,method=method,grid=grid,n=len(group))
                    vals = np.asarray([[r[k] for k in ("em","pa","aa","valid","correct")] for r in group])
                    values[arm] = vals
                    failed = sum(r["status"]!="ok" for r in group)
                    summary.append(dict(**info,arm=arm,em=int(vals[:,0].sum()),pa=vals[:,1].mean(),
                        aa=vals[:,2].mean(),failed=failed,invalid=int(len(group)-failed-vals[:,3].sum()),
                        correct=int(vals[:,4].sum())))
                if grid!="all":
                    continue
                n = len(group)//4
                assert len(set(r["source"] for r in group))==n
                samples = np.random.default_rng(41017).integers(n,size=(10000,n))
                for label,before,after in contrasts:
                    delta = values[after]-values[before]
                    em,pa,aa,valid,correct = delta.T
                    effects = delta[:,:2].reshape(n,4,2).mean(axis=1)*100
                    lo,hi = np.percentile(effects[samples].mean(axis=1),[2.5,97.5],axis=0)
                    comparisons.append(dict(**info,contrast=label,before=before,after=after,
                        em_gain=int(em.sum()),em_wins=int(sum(em>0)),em_losses=int(sum(em<0)),
                        em_pp=100*em.mean(),em_low=lo[0],em_high=hi[0],
                        pa_pp=100*pa.mean(),pa_low=lo[1],pa_high=hi[1],pa_wins=int(sum(pa>0)),
                        pa_losses=int(sum(pa<0)),aa_pp=100*aa.mean(),correct_gain=int(correct.sum())))
    return summary,comparisons


if __name__=="__main__":
    rows = collect()
    summary,comparisons = summarize(rows)
    write("paired.csv",rows)
    write("summary.csv",summary)
    write("contrasts.csv",comparisons)
    for r in summary:
        if r["subset"]=="all" and r["grid"]=="all":
            print(r["method"],r["arm"],r["em"],round(100*r["pa"],4),r["invalid"])
