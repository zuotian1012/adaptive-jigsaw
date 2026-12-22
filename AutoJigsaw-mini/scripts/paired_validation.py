"""Evaluate both static scorers before/after legality enforcement on identical searches."""
import contextlib
import hashlib
import os
from pathlib import Path
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from types import SimpleNamespace
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
os.environ.update(MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from scripts.evaluate_system import read, save, model_for, measure, torch, np
from autojigsaw import assembly
from autojigsaw.data_stream import build_sample, FetchError, ExtractionError, REVISION
import cv2

folder = root / "runs/dev304"
checkpoint = root / "weights/chosen.pt"
digest = read(root / "weights/SHA256.json")["chosen.pt"]
methods = ("gate", "fixed")


def initialize():
    global model
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model, actual = model_for(SimpleNamespace(checkpoint=checkpoint, device="cpu"))
    assert actual == digest


def paired_search(geometry, scores):
    original = assembly.enforce_layout
    record = {}

    def observe(result, size, kinds, table):
        record["before"] = dict(status=result["status"], pieces=result["pieces"])
        start = time.perf_counter()
        repaired = original(result, size, kinds, table)
        record["repair_seconds"] = time.perf_counter()-start
        return repaired

    with patch.object(assembly, "enforce_layout", observe):
        after, _, _ = assembly.static_search(geometry, -scores.cpu().numpy())
    record["after"] = after
    return record


@torch.inference_mode()
def task(job):
    i, spec = job
    path = folder / f"{i:04d}.json"
    row = dict(spec=spec, checkpoint=digest, revision=REVISION)
    for attempt in range(4):
        try:
            sample, geom = build_sample(spec, return_geometry=True)
            break
        except FetchError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
        except ExtractionError:
            save(path, dict(row, status="extraction_failed", error=traceback.format_exc()))
            return "extraction_failed"
    row.update(layout_sha256=str(sample["input_sha256"]), target_sha256=str(sample["target_sha256"]))
    assert row["layout_sha256"] == spec.get("layout_sha256",row["layout_sha256"])
    ids = geom["identities"]
    assert np.array_equal(ids[:,0]*4+ids[:,1], sample["a"])
    assert np.array_equal(ids[:,2]*4+ids[:,3], sample["b"])
    state = model.score_static({k:sample[k] for k in ("patches","a","b","color","shape")})
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        results = {m:paired_search(geom, state.scores[m]) for m in methods}
    truth = {str(j):rc.tolist() for j,rc in enumerate(sample["positions"])}
    for r in results.values():
        for stage in ("before","after"):
            pred = r[stage]
            pred["metrics"] = measure(pred, truth)
    save(path, dict(row, status="ok", results=results))
    return "ok"


if __name__ == "__main__":
    specs = read(root/"data/dev304.json")
    assert specs == read(root/"data/dev48.json") + read(root/"data/dev256.json")
    assert len(set((s["source"], s["grid"]) for s in specs)) == len(specs) == 304
    settings = dict(inputs=specs, revision=REVISION, checkpoint=digest, threads=1, workers=5,
                    device="cpu", methods=list(methods), context=[])
    config = folder/"settings.json"
    if config.exists():
        assert read(config) == settings
    else:
        save(config,settings)
    jobs = [(i,s) for i,s in enumerate(specs) if not (folder/f"{i:04d}.json").exists()]
    failures = []
    start = time.monotonic()
    with ProcessPoolExecutor(settings["workers"], initializer=initialize) as pool:
        futures = {pool.submit(task,job):job[0] for job in jobs}
        for n,f in enumerate(as_completed(futures),1):
            try:
                status = f.result()
            except Exception:
                failures.append(futures[f])
                traceback.print_exc()
                continue
            if n%10==0 or n<=3 or status!="ok":
                print(n,len(jobs),futures[f],status,round(time.monotonic()-start),flush=True)
    if failures:
        raise SystemExit(f"Unfinished records: {failures}")
