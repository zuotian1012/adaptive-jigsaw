"""Bounded parallel baseline runs with verified checkpoints and immutable attempts."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from uuid import uuid4

from .batch import run_one, snapshot_sources, summarize, validate_manifest
from .data.prepare import read_json, sha256
from .data.sample_download import ROOT, local_path


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def checked_records(out: Path, manifest_path: Path, regions_dir: Path, workers: int) -> list[dict]:
    checkpoint = read_json(out/"checkpoint.json")
    if checkpoint["manifest_sha256"] != sha256(manifest_path) or checkpoint["workers"] != workers:
        raise ValueError("Resume configuration differs from frozen run")
    for relative, expected in read_json(out/"code_manifest.json").items():
        if sha256(local_path(ROOT, relative)) != expected:
            raise ValueError(f"Resume source/configuration changed: {relative}")
    region_hashes = {p.name: sha256(p) for p in regions_dir.glob("*.json")}
    if region_hashes != checkpoint["region_hashes"]:
        raise ValueError("Resume input region files changed")
    manifest = read_json(manifest_path)
    seen, records = set(), []
    for item in checkpoint["completed"]:
        path = local_path(out, item["record_path"])
        for name, expected in item["artifact_sha256"].items():
            if sha256(local_path(path.parent, name)) != expected:
                raise ValueError(f"Resume artifact changed: {path.parent/name}")
        record = read_json(path)
        if record["sample_id"] not in manifest["sample_ids"] or record["sample_id"] in seen:
            raise ValueError("Duplicate or unexpected resume sample")
        seen.add(record["sample_id"])
        records.append(record)
    return records


def run_large(manifest_path: Path, regions_dir: Path, raw: Path,
              workers: int = 4, resume: Path | None = None, on_started=None) -> Path:
    if not 1 <= workers <= 4:
        raise ValueError("Use 1..4 parallel puzzles")
    manifest = read_json(manifest_path)
    validate_manifest(manifest, raw)
    if resume is not None:
        out = resume.resolve()
        records = checked_records(out, manifest_path, regions_dir, workers)
        checkpoint = read_json(out/"checkpoint.json")
        if checkpoint["status"] == "running":
            # Caller must only resume after the old coordinator has exited.
            import os
            if checkpoint.get("coordinator_pid") == os.getpid():
                raise ValueError("Coordinator is already running")
    else:
        out = ROOT/"runs"/("large-baseline-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid4().hex[:8])
        out.mkdir(parents=True)
        snapshot_sources(out, manifest_path, regions_dir)
        records = []
        checkpoint = {"manifest_sha256": sha256(manifest_path), "workers": workers,
                      "region_hashes": {p.name: sha256(p) for p in regions_dir.glob("*.json")},
                      "completed": [], "sample_count": len(manifest["sample_ids"])}
    # OS-held advisory lock prevents two coordinators from using one checkpoint.
    lock = (out/"coordinator.lock").open("a+b")
    lock.seek(0)
    if lock.read(1) == b"":
        lock.write(b"0")
        lock.flush()
    lock.seek(0)
    import os
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        checkpoint.update(status="running", coordinator_pid=os.getpid())
        atomic_json(out/"checkpoint.json", checkpoint)
        if on_started is not None:
            on_started(out)
        done = {r["sample_id"] for r in records}
        remaining = [sid for sid in manifest["sample_ids"] if sid not in done]
        print(json.dumps({"large_batch_dir": str(out), "remaining": len(remaining), "workers": workers}), flush=True)
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {}
            for sid in remaining:
                folder = out/"attempts"/(sid+"-"+uuid4().hex[:8])
                future = pool.submit(run_one, sid, manifest, regions_dir, raw, out, folder)
                pending[future] = folder
            for future in as_completed(pending):
                record = future.result()
                folder = pending[future]
                records.append(record)
                checkpoint["completed"].append({"record_path": (folder/"record.json").relative_to(out).as_posix(),
                    "artifact_sha256": {name: sha256(folder/name) for name in ("record.json", "predictions.json", "metrics.json")}})
                checkpoint["elapsed_current_session_seconds"] = time.perf_counter()-started
                atomic_json(out/"checkpoint.json", checkpoint)
                atomic_json(out/"progress.json", {"completed_records": len(records), "total": len(manifest["sample_ids"]),
                    "partial_summary_completed_only": summarize(records, [r["sample_id"] for r in records])})
                print(f"{len(records)}/{len(manifest['sample_ids'])}: {record['sample_id']} {record['status']} "
                      f"{record['metrics']['strict']['correct_positions']}/{manifest['grid_size']**2}", flush=True)
        ordered = sorted(records, key=lambda r: manifest["sample_ids"].index(r["sample_id"]))
        summary = summarize(ordered, manifest["sample_ids"])
        summary.update(protocol=manifest.get("protocol", "large-train4x4-v1"), grid_size=manifest["grid_size"], workers=workers,
                       extraction_pool_workers=manifest["solver"].get("extract_workers"),
                       scope="Frozen random training subset; input pixel loss is not an exclusion criterion.")
        atomic_json(out/"records.json", {"records": ordered})
        atomic_json(out/"summary.json", summary)
        checkpoint["status"] = "complete"
        atomic_json(out/"checkpoint.json", checkpoint)
        return out
    finally:
        lock.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--regions-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT/"data/raw/JigShape")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args(argv)
    out = run_large(args.manifest, args.regions_dir, args.data_root, args.workers, args.resume)
    print(json.dumps({"batch_dir": str(out), **read_json(out/"summary.json")}, ensure_ascii=False, indent=2))
