"""Frozen small-batch development runs; failures remain in every denominator."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time
import traceback
from uuid import uuid4

from .data.prepare import prepare_sample, read_json, sha256, load_prepared
from .data.sample_download import ROOT, local_path, verify_file
from .evaluation.metrics import evaluate, load_jigshape_truth
from .solvers.smoke import write_json
from .solvers.zolver import run_prepared


def validate_manifest(manifest: dict, raw: Path) -> None:
    ids = manifest["sample_ids"]
    if not ids or len(set(ids)) != len(ids) or manifest["split"] != "train":
        raise ValueError("Expected distinct nonempty training sample IDs")
    if any(not isinstance(s, str) or Path(s).name != s or '/' in s or '\\' in s or ':' in s for s in ids):
        raise ValueError("Unsafe sample ID")
    if type(manifest["grid_size"]) is not int or manifest["grid_size"] < 2:
        raise ValueError("Expected a grid of at least 2x2")
    split_path = raw / "split_index.json"
    if sha256(split_path) != manifest["split_index_sha256"]:
        raise ValueError("Split index checksum mismatch")
    splits = read_json(split_path)["splits"]
    for sid in ids:
        if [name for name, members in splits.items() if sid in members] != ["train"]:
            raise ValueError(f"Sample is not exclusively training data: {sid}")
    g = manifest["grid_size"]
    expected = {f"train/grid_{g}x{g}/{sid}/{name}" for sid in ids
                for name in (("layout.png", "source.png", "ground_truth.json") if manifest.get("download_source", True)
                             else ("layout.png", "ground_truth.json"))}
    paths = [f["path"] for f in manifest["files"]]
    if len(set(paths)) != len(paths) or set(paths) != expected:
        raise ValueError("Manifest files do not exactly cover the frozen sample list")
    for entry in manifest["files"]:
        verify_file(local_path(raw, entry["path"]).read_bytes(), entry)
    options = manifest["solver"]
    if options.get("edge_extraction", "upstream") not in ("upstream", "mask-frame-v1"):
        raise ValueError("Unknown edge extraction mode")
    if options.get("edge_extraction") == "mask-frame-v1" and options["alignment"] != "mask-grid-v2":
        raise ValueError("Frame edges require mask-grid-v2")
    timeout = options["timeout_seconds"]
    if options["no_rotation"] is not True or options["alignment"] not in ("mask-grid", "mask-grid-v2"):
        raise ValueError("This batch protocol requires translation-only mask-grid placement")
    if not isinstance(timeout, (int, float)) or not 0 < timeout < float("inf"):
        raise ValueError("Invalid batch timeout")


def summarize(records: list[dict], expected_ids: list[str]) -> dict:
    actual = [r["sample_id"] for r in records]
    if len(actual) != len(set(actual)) or set(actual) != set(expected_ids):
        raise ValueError("Missing, duplicate or unexpected batch records")
    n = len(records)
    if not n:
        raise ValueError("Empty batch")
    scores = [r["metrics"]["strict"] for r in records]
    pieces = sum(s["expected_pieces"] for s in scores)
    adjacencies = sum(s["expected_directed_adjacencies"] for s in scores)
    return {"sample_count": n, "statuses": dict(Counter(r["status"] for r in records)),
            "completed": sum(r["status"] == "ok" for r in records),
            "valid_layouts": sum(s["valid_layout"] and r["status"] == "ok" for r, s in zip(records, scores)),
            "exact_position_matches": sum(s["exact_match"] for s in scores),
            "exact_position_rate": sum(s["exact_match"] for s in scores)/n,
            "correct_positions": sum(s["correct_positions"] for s in scores), "expected_pieces": pieces,
            "position_accuracy": sum(s["correct_positions"] for s in scores)/pieces,
            "correct_directed_adjacencies": sum(s["true_positive_directed_adjacencies"] for s in scores),
            "expected_directed_adjacencies": adjacencies,
            "adjacency_recall": sum(s["true_positive_directed_adjacencies"] for s in scores)/adjacencies,
            "input_geometry_supported": sum(r.get("input_geometry_supported") is True for r in records),
            "translation_audits_passed": sum(r.get("translation_audit_passed") is True for r in records),
            "denominator_note": "All frozen samples, including preprocessing, geometry, solver failures and timeouts."}


def snapshot_sources(out: Path, manifest_path: Path, regions_dir: Path) -> None:
    destination = out / "source_snapshot"
    files = [p for folder in ("src", "scripts", "tests", "configs")
             for p in (ROOT/folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    files += [ROOT/p for p in ("pyproject.toml", "requirements-win-py311.lock.txt",
                               "third_party/UPSTREAM.json", "third_party/patches/fixed-orientation.patch")]
    hashes = {}
    for path in files:
        rel = path.relative_to(ROOT)
        target = destination/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        hashes[rel.as_posix()] = sha256(path)
    write_json(out / "code_manifest.json", hashes)
    # Preserve the rules used for this run even when later documentation evolves.
    shutil.copyfile(ROOT/"docs/experiment_protocol.md", out/"experiment_protocol.md")
    shutil.copyfile(manifest_path, out / "batch_manifest.json")
    if regions_dir.exists():
        shutil.copytree(regions_dir, out / "input_regions")


def run_one(sid: str, manifest: dict, regions_dir: Path, raw: Path, out: Path,
            folder: Path | None = None) -> dict:
    grid = manifest["grid_size"]
    puzzle_id = f"train/grid_{grid}x{grid}/{sid}"
    folder = folder or out/sid
    folder.mkdir(parents=True)
    record = {"sample_id": sid, "puzzle_id": puzzle_id}
    prediction = {"schema_version": 1, "puzzle_id": puzzle_id,
                  "method": ("zolver_fixed_orientation_mask_frame_v1" if manifest["solver"].get("edge_extraction") == "mask-frame-v1" else "zolver_fixed_orientation_mask_grid_v2" if manifest["solver"]["alignment"] == "mask-grid-v2"
                             else "zolver_fixed_orientation_mask_grid"), "status": "preprocess_failed", "pieces": []}
    stage = "preprocess"
    tick = time.perf_counter()
    try:
        config_path = regions_dir/(sid+".json")
        config = read_json(config_path)
        if config["puzzle_id"] != puzzle_id or config["input_path"] != puzzle_id+"/layout.png":
            raise ValueError("Input regions belong to a different sample")
        prepared = prepare_sample(config_path, raw)
        metadata, labels = load_prepared(prepared)
        record.update(prepared_sample=str(prepared), preparation_seconds=time.perf_counter()-tick,
                      prepared_checks=metadata["checks"])
        # Input-only readiness diagnostic, independent of whether extraction/solve later succeeds.
        import numpy as np
        from .solvers.geometry import frame_for_alignment, common_cell
        try:
            frames = {p["piece_id"]: frame_for_alignment(np.argwhere(labels == p["mask_value"]), manifest["solver"]["alignment"])
                      for p in metadata["pieces"]}
            size = common_cell(frames)
            record.update(input_geometry_supported=True, inferred_cell_size_wh=list(size))
            write_json(folder/"mask_geometry.json", frames)
        except ValueError as error:
            record.update(input_geometry_supported=False, input_geometry_error=str(error))
        stage = "execution"
        run_dir, prediction = run_prepared(prepared, **{
            "timeout": manifest["solver"]["timeout_seconds"], "no_rotation": True, "alignment": manifest["solver"]["alignment"],
                **({"extract_workers": manifest["solver"]["extract_workers"]} if "extract_workers" in manifest["solver"] else {}),
                **({"compact_pixels": manifest["solver"]["compact_pixels"]} if "compact_pixels" in manifest["solver"] else {}),
                **({"edge_extraction": manifest["solver"]["edge_extraction"]} if "edge_extraction" in manifest["solver"] else {})})
        record["run_dir"] = str(run_dir)
        if (run_dir/"frame_edge_audit.json").exists():
            record["frame_edge_audit"] = read_json(run_dir/"frame_edge_audit.json")
        record["solver_timing_seconds"] = prediction["timing_seconds"]
        for name, key in [("geometry_alignment.json", "geometry_alignment"),
                          ("worker_result.json", "worker_result")]:
            if (run_dir/name).exists():
                record[key] = read_json(run_dir/name)
        if (run_dir/"translation_audit.json").exists():
            record["translation_audit_passed"] = read_json(run_dir/"translation_audit.json")["all_translation_only"]
    except Exception:
        prediction.update(status="preprocess_failed" if stage == "preprocess" else "execution_failed",
                          error=traceback.format_exc(), pieces=[])
        record["error"] = prediction["error"]
    record.update(status=prediction["status"], sample_total_seconds=time.perf_counter()-tick)
    write_json(folder/"predictions.json", prediction)
    # Target labels are opened only here, after prediction is finalized.
    truth_path = local_path(raw, puzzle_id+"/ground_truth.json")
    truth = load_jigshape_truth(truth_path, puzzle_id)
    result = evaluate(prediction, truth)
    result["provenance"] = {"predictions_sha256": sha256(folder/"predictions.json"),
                            "ground_truth_sha256": sha256(truth_path)}
    write_json(folder/"metrics.json", result)
    record["metrics"] = result
    write_json(folder/"record.json", record)
    return record


def run_batch(manifest_path: Path, regions_dir: Path, raw: Path) -> Path:
    manifest = read_json(manifest_path)
    validate_manifest(manifest, raw)
    out = ROOT/"runs"/("batch-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid4().hex[:8])
    out.mkdir(parents=True)
    snapshot_sources(out, manifest_path, regions_dir)
    write_json(out/"state.json", {"status": "running", "sample_ids": manifest["sample_ids"]})
    records = []
    for sid in manifest["sample_ids"]:
        record = run_one(sid, manifest, regions_dir, raw, out)
        records.append(record)
        write_json(out/"progress.json", {"completed_records": len(records), "total": len(manifest["sample_ids"]), "records": records})
        print(f"{sid}: {record['status']}, positions {record['metrics']['strict']['correct_positions']}/{record['metrics']['strict']['expected_pieces']}", flush=True)
    summary = summarize(records, manifest["sample_ids"])
    new = [r for r in records if r["sample_id"] != "DIV2K_0001"]
    if new:
        summary["excluding_previous_development_sample"] = summarize(new, [r["sample_id"] for r in new])
    write_json(out/"summary.json", summary)
    write_json(out/"state.json", {"status": "complete", "record_count": len(records), "sample_ids": manifest["sample_ids"]})
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT/"configs/jigshape_train8.json")
    parser.add_argument("--regions-dir", type=Path, default=ROOT/"configs/jigshape_train8_regions")
    parser.add_argument("--data-root", type=Path, default=ROOT/"data/raw/JigShape")
    args = parser.parse_args(argv)
    out = run_batch(args.manifest, args.regions_dir, args.data_root)
    print(json.dumps({"batch_dir": str(out), **read_json(out/"summary.json")}, ensure_ascii=False, indent=2))
    return 0
