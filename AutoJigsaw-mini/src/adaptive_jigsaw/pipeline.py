"""Batch orchestration. Nothing runs until a command explicitly calls run()."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
import importlib.util
import importlib.metadata
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
import traceback
from adaptive_jigsaw.common import file_hash, fingerprint, read_json, sample_key, write_json
from adaptive_jigsaw.config import ROOT, project_path
from adaptive_jigsaw.data.download import build_manifest, cleanup_sample, download_sample
from adaptive_jigsaw.data.jigshape import load_ground_truth
from adaptive_jigsaw.data.prepare import cleanup_prepared, prepare_sample
from adaptive_jigsaw.evaluation.metrics import evaluate
from adaptive_jigsaw.execution import ordered_prefetch
from adaptive_jigsaw.reporting import Reporter, summarize
from adaptive_jigsaw.upstream import verify

def code_hashes() -> dict:
    paths = sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "scripts").glob("*.py"))
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in paths}

def environment_info() -> dict:
    versions = {}
    for name in ("numpy", "scipy", "opencv-python", "numba", "Pillow", "matplotlib", "PyYAML"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": sys.version, "executable": sys.executable, "platform": sys.platform, "versions": versions}

def preflight(config: dict) -> dict:
    for module in ("numpy", "scipy", "cv2", "numba", "PIL", "matplotlib", "yaml"):
        if importlib.util.find_spec(module) is None:
            raise RuntimeError(f"Missing dependency: {module}; install requirements.txt first")
    return verify(project_path(config["solver"]["source_dir"]), config["solver"].get("upstream_commit"))

def _kill(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        import signal
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if process.poll() is None:
        process.kill()
    process.wait()

def native_subprocess(config: dict, prepared: Path, output: Path, shared_cache: Path | None = None) -> dict:
    request = {"prepared": str(prepared / "prepared.png"), "mapping": str(prepared / "mapping.json"),
               "labels": str(prepared / "labels.png"), "source": str(project_path(config["solver"]["source_dir"])),
               "runtime": str(output / "runtime"), "options": config["solver"],
               "result": str(output / "native_result.json")}
    if shared_cache is not None:
        request["shared_cache"] = str(shared_cache)
    write_json(output / "request.json", request)
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    environment["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + environment.get("PYTHONPATH", "")
    command = [sys.executable, "-B", "-m", "adaptive_jigsaw.native_worker", str(output / "request.json")]
    started = time.perf_counter()
    with (output / "solver.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
                                   start_new_session=os.name != "nt")
        try:
            process.wait(timeout=config["solver"]["timeout_seconds"])
        except subprocess.TimeoutExpired:
            _kill(process)
            return {"status": "timeout", "pieces": [], "error": "Native extraction/solve process exceeded its configured timeout",
                    "timing_seconds": {"process": time.perf_counter() - started}}
        except BaseException:
            _kill(process)
            raise
    path = output / "native_result.json"
    if process.returncode or not path.is_file():
        return {"status": "worker_failed", "pieces": [], "error": f"Worker exit code {process.returncode}; see solver.log",
                "timing_seconds": {"process": time.perf_counter() - started}}
    result = read_json(path)
    result.setdefault("timing_seconds", {})["process"] = time.perf_counter() - started
    return result

def _failure_metrics(grid: int) -> dict:
    return {"pa": 0.0, "aa": 0.0, "rotation_accuracy": 0.0, "em": 0.0, "valid_layout": False,
            "wrong_piece_ids": [str(i) for i in range(grid * grid)]}

def fetch_sample(sample: dict, manifest: dict, config: dict) -> dict:
    started = time.perf_counter()
    try:
        checksums = download_sample(manifest, sample, project_path(config["data"]["raw_dir"]), config["data"])
        return {"checksums": checksums, "seconds": time.perf_counter() - started}
    except Exception:
        return {"error": traceback.format_exc(), "seconds": time.perf_counter() - started}

def process_sample(sample: dict, manifest: dict, config: dict, run: Path, run_fingerprint: str,
                   downloaded: dict | None = None, download_wait_seconds: float = 0.0) -> dict:
    key = sample_key(sample)
    output = run / "samples" / key
    output.mkdir(parents=True, exist_ok=True)
    existing = output / "result.json"
    if existing.exists():
        record = read_json(existing)
        if record.get("run_fingerprint") != run_fingerprint or record.get("sample_key") != key:
            raise ValueError("Existing result belongs to a different input/configuration/version")
        return record
    raw_root, prepared_root = project_path(config["data"]["raw_dir"]), project_path(config["data"]["prepared_dir"])
    raw = raw_root / key
    prepared = prepared_root / run.name / key
    started = time.perf_counter()
    record = {**sample, "sample_key": key, "schema_version": 1, "run_fingerprint": run_fingerprint,
              "random_rotation": config["preprocessing"]["random_rotation"], "status": "running",
              "stage": "download", "pieces": [], "timing_seconds": {},
              "metrics": _failure_metrics(sample["grid_size"])}
    try:
        if downloaded is None:
            stage_started = time.perf_counter()
            record["input_checksums"] = download_sample(manifest, sample, raw_root, config["data"])
            record["timing_seconds"]["download"] = time.perf_counter() - stage_started
        else:
            record["download_overlapped"] = True
            record["timing_seconds"].update(download=downloaded["seconds"], download_wait=download_wait_seconds)
            if downloaded.get("error"):
                raise RuntimeError(downloaded["error"])
            record["input_checksums"] = downloaded["checksums"]
        record["stage"] = "preprocess"
        if prepared.exists():
            cleanup_prepared(prepared, prepared_root)
        stage_started = time.perf_counter()
        record["preprocessing"] = prepare_sample(raw / "layout.png", prepared, sample["grid_size"],
                                                 config["preprocessing"], config["experiment"]["seed"])
        record["timing_seconds"]["prepare"] = time.perf_counter() - stage_started
        record["stage"] = "native"
        native = native_subprocess(config, prepared, output, run / "runtime_cache")
        record.update(status=native["status"], pieces=native.get("pieces", []))
        record["timing_seconds"].update(native.get("timing_seconds", {}))
        if native.get("error"):
            record["error"] = native["error"]
        record["stage"] = "evaluation"
        # Targets are read only here, after the isolated solver has returned.
        truth = load_ground_truth(raw / "ground_truth.json", sample["grid_size"])
        augmentation = read_json(prepared / "augmentation.json")
        rotations = {ident: info["restore_rotation_quarters"] for ident, info in augmentation.items()}
        record["evaluation_target"] = {"positions": truth, "rotations": rotations}
        record["metrics"] = evaluate(record["pieces"], truth, rotations, execution_ok=record["status"] == "ok")
        record["stage"] = "completed"
    except Exception:
        record["status"] = {"download": "download_failed", "preprocess": "preprocess_failed",
                            "native": "worker_failed", "evaluation": "evaluation_failed"}.get(record["stage"], "failed")
        record["error"] = traceback.format_exc()
    record["timing_seconds"]["total"] = time.perf_counter() - started + download_wait_seconds
    write_json(existing, record)
    if config["data"]["cleanup_downloaded"]:
        warnings = []
        try:
            if prepared.exists():
                cleanup_prepared(prepared, prepared_root)
        except Exception as exc:
            warnings.append(f"Prepared-cache cleanup skipped: {exc}")
        try:
            if raw.exists():
                cleanup_sample(raw_root, sample, manifest)
        except Exception as exc:
            warnings.append(f"Raw-cache cleanup skipped: {exc}")
        if warnings:
            record["cleanup_warnings"] = warnings
            write_json(existing, record)
    return record

def run_serial_prefetch(samples, manifest, config, directory, identity, reporter):
    scheduled = []
    sequence = {sample_key(sample): index + 1 for index, sample in enumerate(samples)}
    pending = (sample for sample in samples if sample_key(sample) not in reporter.known)
    try:
        with closing(ordered_prefetch(pending, lambda item: fetch_sample(item, manifest, config),
                     workers=config["data"]["download_workers"], capacity=config["data"]["batch_size"],
                     on_submit=scheduled.append)) as prefetched:
            for sample, downloaded, wait_seconds in prefetched:
                key = sample_key(sample)
                write_json(directory / "status.json", {"stage": "running", "recorded": len(reporter.known),
                           "planned": len(samples), "current_sample": sample,
                           "sequence_position": sequence[key],
                           "sample_started_utc": datetime.now(timezone.utc).isoformat(),
                           "solver_workers": 1, "download_workers": config["data"]["download_workers"]})
                print(f"Solving {sequence[key]}/{len(samples)}: {key}", flush=True)
                cycle_started = time.perf_counter()
                record = process_sample(sample, manifest, config, directory, identity, downloaded, wait_seconds)
                record["timing_seconds"]["serial_cycle"] = time.perf_counter() - cycle_started + wait_seconds
                write_json(directory / "samples" / key / "result.json", record)
                summary = reporter.update([record])
                write_json(directory / "status.json", {"stage": "completed" if summary["complete"] else "running",
                           "recorded": summary["recorded"], "planned": summary["planned"],
                           "last_completed": sample, "current_sample": None})
                print(f"Recorded {summary['recorded']}/{summary['planned']}: grid={sample['grid_size']} "
                      f"status={record['status']} seconds={record['timing_seconds']['serial_cycle']:.2f}", flush=True)
                if record["status"] == "worker_failed":
                    raise RuntimeError("Worker/environment failure recorded; inspect logs before resuming")
    finally:
        # ordered_prefetch closes its threads before this point. Remove only
        # owned, already-downloaded lookahead items not consumed by this run.
        warnings = []
        if config["data"]["cleanup_downloaded"]:
            raw_root = project_path(config["data"]["raw_dir"])
            for sample in scheduled:
                if sample_key(sample) not in reporter.known and (raw_root / sample_key(sample)).exists():
                    try:
                        cleanup_sample(raw_root, sample, manifest)
                    except Exception as exc:
                        warnings.append({"sample_key": sample_key(sample), "error": str(exc)})
        if warnings:
            write_json(directory / "prefetch_cleanup_warnings.json", warnings)

def run(config: dict, *, resume: Path | None = None, destination: Path | None = None) -> Path:
    upstream = preflight(config)
    source = code_hashes()
    environment = environment_info()
    if resume:
        directory = resume.resolve()
        frozen = read_json(directory / "run.json")
        manifest = read_json(directory / "manifest.json")
        identity = fingerprint({"config": config, "source": source, "upstream": upstream["commit"], "manifest": manifest})
        if identity != frozen["run_fingerprint"]:
            raise ValueError("Resume requires identical code, configuration, upstream and frozen sample manifest")
        previous_environment = read_json(directory / "environment.json")
        if any(environment[key] != previous_environment[key] for key in ("python", "platform", "versions")):
            raise ValueError("Python/dependency environment differs; start a new run to avoid mixing results")
    else:
        manifest = build_manifest(config)
        name = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_utc_") + secrets.token_hex(3)
        directory = destination.resolve() if destination else project_path(config["output"]["run_dir"]) / name
        directory.mkdir(parents=True, exist_ok=False)
        identity = fingerprint({"config": config, "source": source, "upstream": upstream["commit"], "manifest": manifest})
        write_json(directory / "manifest.json", manifest)
        write_json(directory / "run.json", {"schema_version": 1, "run_fingerprint": identity, "config": config,
                                            "source_hashes": source, "upstream": upstream, "dataset_revision": manifest["revision"]})
        write_json(directory / "environment.json", environment)
    print(f"Run directory: {directory}", flush=True)
    reporter = Reporter(directory)
    samples, size = manifest["samples"], config["data"]["batch_size"]
    if config["solver"]["workers"] == 1:
        try:
            run_serial_prefetch(samples, manifest, config, directory, identity, reporter)
        except BaseException as exc:
            write_json(directory / "status.json", {"stage": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                       "recorded": len(reporter.known), "planned": len(samples), "error": str(exc)})
            raise
        write_json(directory / "status.json", {"stage": "completed" if reporter.summary["complete"] else "incomplete",
                                               "recorded": reporter.summary["recorded"], "planned": reporter.summary["planned"]})
        return directory
    for offset in range(0, len(samples), size):
        batch = [sample for sample in samples[offset:offset + size] if sample_key(sample) not in reporter.known]
        if not batch:
            continue
        with ThreadPoolExecutor(max_workers=config["solver"]["workers"]) as pool:
            records = list(pool.map(lambda sample: process_sample(sample, manifest, config, directory, identity), batch))
        summary = reporter.update(records)
        write_json(directory / "status.json", {"stage": "completed" if summary["complete"] else "running",
                                               "recorded": summary["recorded"], "planned": summary["planned"]})
        print(f"Recorded {summary['recorded']}/{summary['planned']}", flush=True)
        if any(record["status"] == "worker_failed" for record in records):
            raise RuntimeError("Worker/environment failure recorded; inspect logs before resuming. Native solve failures do not trigger this stop.")
    write_json(directory / "status.json", {"stage": "completed" if reporter.summary["complete"] else "incomplete",
                                           "recorded": reporter.summary["recorded"], "planned": reporter.summary["planned"]})
    return directory

def reevaluate(directory: Path) -> dict:
    manifest = read_json(directory / "manifest.json")
    for sample in manifest["samples"]:
        path = directory / "samples" / sample_key(sample) / "result.json"
        if not path.exists():
            continue
        record = read_json(path)
        target = record.get("evaluation_target")
        if target:
            record["metrics"] = evaluate(record.get("pieces", []), target["positions"], target["rotations"],
                                         execution_ok=record["status"] == "ok")
            write_json(path, record)
    return summarize(directory)


def run_examples(config: dict, destination: Path, *, seed: int = 20261101) -> dict:
    """Four random train samples, original scoring, and one compact output folder."""
    import copy
    import random
    import re
    import shutil
    from adaptive_jigsaw.common import safe_id
    from adaptive_jigsaw.data.download import HubClient

    config = copy.deepcopy(config)
    config["preprocessing"]["random_rotation"] = False
    upstream = preflight(config)
    directory = destination.resolve()
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("Example output must be empty; existing results are never overwritten")
    directory.mkdir(parents=True, exist_ok=True)
    runtime = directory / "_runtime"
    data = config["data"]
    revision = data["revision"]
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("Examples require a fixed dataset commit")
    client = HubClient(data["repo_id"], data["download_retries"], data["download_timeout_seconds"])
    index = client.json(client.url(revision, "split_index.json"))
    ids = index["splits"]["train"]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate train IDs in the dataset index")
    chosen = random.Random(seed).sample(sorted(safe_id(ident) for ident in ids), 4)
    samples = [{"puzzle_id": ident, "split": "train", "grid_size": grid}
               for grid, ident in zip((4, 8, 12, 16), chosen)]
    summary = {"stage": "running", "recorded": 0, "planned": 4, "seed": seed,
               "samples": samples, "results": [], "dataset": data["repo_id"],
               "dataset_revision": revision, "upstream_commit": upstream["commit"],
               "source_hashes": code_hashes(), "environment": environment_info(),
               "random_rotation": False, "extraction_workers": config["solver"].get("extraction_workers", 1),
               "preprocessing": config["preprocessing"], "solver_options": config["solver"],
               "started_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid()}
    write_json(directory / "summary.json", summary)
    print("Selected:", samples, flush=True)
    try:
        for sample in samples:
            grid = sample["grid_size"]
            key = sample_key(sample)
            folder = directory / f"{grid}x{grid}"
            folder.mkdir()
            work = runtime / f"{grid}x{grid}"
            prepared = work / "prepared"
            native_output = work / "native"
            native_output.mkdir(parents=True)
            summary.update(current_sample=sample, current_stage="download")
            write_json(directory / "summary.json", summary)
            print(f"Solving {grid}x{grid}: {sample['puzzle_id']}", flush=True)
            started = time.perf_counter()
            record = {**sample, "sample_key": key, "status": "running", "stage": "download",
                      "pieces": [], "metrics": _failure_metrics(grid), "timing_seconds": {}}
            try:
                stamp = time.perf_counter()
                for name in ("layout.png", "ground_truth.json"):
                    client.download(revision, f"{key}/{name}", folder / name)
                record["input_checksums"] = {name: file_hash(folder / name)
                                             for name in ("layout.png", "ground_truth.json")}
                record["timing_seconds"]["download"] = time.perf_counter() - stamp
                record["stage"] = "preprocess"
                stamp = time.perf_counter()
                record["preprocessing"] = prepare_sample(folder / "layout.png", prepared, grid,
                                                          config["preprocessing"], seed)
                record["timing_seconds"]["prepare"] = time.perf_counter() - stamp
                shutil.copyfile(prepared / "prepared.png", folder / "prepared.png")
                record["stage"] = "native"
                summary["current_stage"] = "native"
                write_json(directory / "summary.json", summary)
                native = native_subprocess(config, prepared, native_output, runtime / "cache")
                record.update(status=native["status"], pieces=native.get("pieces", []))
                record["timing_seconds"].update(native.get("timing_seconds", {}))
                if native.get("error"):
                    record["error"] = native["error"]
                record["stage"] = "evaluation"
                truth = load_ground_truth(folder / "ground_truth.json", grid)
                augmentation = read_json(prepared / "augmentation.json")
                rotations = {ident: info["restore_rotation_quarters"] for ident, info in augmentation.items()}
                record["metrics"] = evaluate(record["pieces"], truth, rotations,
                                               execution_ok=record["status"] == "ok")
                record["stage"] = "completed"
            except Exception:
                record["status"] = {"download": "download_failed", "preprocess": "preprocess_failed",
                                    "native": "worker_failed", "evaluation": "evaluation_failed"}[record["stage"]]
                record["error"] = traceback.format_exc()
            record["timing_seconds"]["total"] = time.perf_counter() - started
            if (native_output / "solver.log").exists():
                shutil.copyfile(native_output / "solver.log", folder / "solver.log")
            write_json(folder / "result.json", record)
            summary["results"].append({**sample, "status": record["status"],
                "layout_decided": bool(record["pieces"]), "timing_seconds": record["timing_seconds"],
                "metrics": {name: record["metrics"].get(name) for name in
                            ("pa", "aa", "rotation_accuracy", "em", "valid_layout")}})
            summary.update(recorded=len(summary["results"]), current_sample=None, current_stage=None)
            write_json(directory / "summary.json", summary)
            print(f"Recorded {grid}x{grid}: {record['status']}, PA={record['metrics']['pa']:.4f}, "
                  f"seconds={record['timing_seconds']['total']:.2f}", flush=True)
        summary.update(stage="completed", finished_utc=datetime.now(timezone.utc).isoformat())
    except BaseException:
        summary.update(stage="interrupted", error=traceback.format_exc())
        raise
    finally:
        write_json(directory / "summary.json", summary)
        if runtime.exists():
            resolved = runtime.resolve()
            if resolved.parent != directory or runtime.is_symlink():
                raise ValueError("Refusing cleanup outside the example runtime directory")
            shutil.rmtree(resolved)
    return summary
