"""Thin command dispatch; core implementations live in package modules."""
from __future__ import annotations
import argparse
from pathlib import Path
from adaptive_jigsaw.common import fingerprint, read_json, sample_key, write_json
from adaptive_jigsaw.config import load_config, project_path

def _parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--limit-per-group", type=int)
    parser.add_argument("--random-rotation", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--check", action="store_true", help="Validate local configuration only; no download or experiment")
    return parser

def _config(args) -> dict:
    return load_config(args.config, limit=args.limit_per_group, random_rotation=args.random_rotation)

def _manifest(args, config: dict) -> tuple[Path, dict]:
    from adaptive_jigsaw.data.download import build_manifest
    path = Path(args.manifest).resolve()
    selection = {k: config["data"].get(k) for k in ("repo_id", "revision", "splits", "grids", "limit_per_group", "sample_ids",
                                                   "counts_per_grid", "sampling", "schedule")}
    selection["sampling_seed"] = config["experiment"]["seed"]
    signature = fingerprint(selection)
    if path.exists():
        manifest = read_json(path)
        if manifest.get("selection_fingerprint") != signature:
            raise ValueError("Manifest selection differs; choose another --manifest path")
    else:
        manifest = build_manifest(config)
        manifest["selection_fingerprint"] = signature
        write_json(path, manifest)
    return path, manifest

def main_download(argv=None) -> int:
    parser = _parser("Download exactly one bounded JigShape batch")
    parser.add_argument("--manifest", default="data/download_manifest.json")
    parser.add_argument("--batch-index", type=int, default=0)
    args = parser.parse_args(argv)
    config = _config(args)
    if args.check:
        print("Configuration syntax/values valid; no network access performed")
        return 0
    if args.batch_index < 0:
        parser.error("--batch-index must be nonnegative")
    from adaptive_jigsaw.data.download import download_sample
    path, manifest = _manifest(args, config)
    size = config["data"]["batch_size"]
    batch = manifest["samples"][args.batch_index * size:(args.batch_index + 1) * size]
    if not batch:
        raise ValueError("Selected batch is outside the manifest")
    for sample in batch:
        download_sample(manifest, sample, project_path(config["data"]["raw_dir"]), config["data"])
        print("Downloaded", sample_key(sample), flush=True)
    print(f"Frozen manifest: {path}; downloaded only batch {args.batch_index}")
    return 0

def main_prepare(argv=None) -> int:
    parser = _parser("Prepare one previously downloaded batch without solving")
    parser.add_argument("--manifest", default="data/download_manifest.json")
    parser.add_argument("--batch-index", type=int, default=0)
    args = parser.parse_args(argv)
    config = _config(args)
    if args.check:
        print("Configuration valid; no preprocessing performed")
        return 0
    if args.batch_index < 0:
        parser.error("--batch-index must be nonnegative")
    from adaptive_jigsaw.data.prepare import prepare_sample
    manifest = read_json(args.manifest)
    if manifest["repo_id"] != config["data"]["repo_id"]:
        raise ValueError("Manifest repository differs from configuration")
    size = config["data"]["batch_size"]
    batch = manifest["samples"][args.batch_index * size:(args.batch_index + 1) * size]
    if not batch:
        raise ValueError("Selected batch is outside the manifest")
    signature = fingerprint({"manifest": manifest["revision"], "preprocessing": config["preprocessing"],
                             "seed": config["experiment"]["seed"]})[:16]
    for sample in batch:
        raw = project_path(config["data"]["raw_dir"]) / sample_key(sample)
        output = project_path(config["data"]["prepared_dir"]) / "manual" / signature / sample_key(sample)
        if output.exists():
            raise FileExistsError(f"Prepared output already exists; not overwriting: {output}")
        prepare_sample(raw / "layout.png", output, sample["grid_size"], config["preprocessing"],
                       config["experiment"]["seed"])
        print("Prepared", sample_key(sample), flush=True)
    return 0

def main_run(argv=None) -> int:
    parser = _parser("Original Zolver batch baseline; no random input rotation by default")
    parser.add_argument("--run-dir", type=Path, help="New, nonexistent output directory")
    parser.add_argument("--resume-run", type=Path, help="Resume the exact frozen run")
    args = parser.parse_args(argv)
    if args.run_dir and args.resume_run:
        parser.error("--run-dir and --resume-run are mutually exclusive")
    config = _config(args)
    from adaptive_jigsaw.pipeline import preflight, run
    if args.check:
        preflight(config)
        print("Local dependencies, configuration and upstream checksums valid; no experiment started")
        return 0
    run(config, resume=args.resume_run, destination=args.run_dir)
    return 0

def main_evaluate(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Recompute metrics from saved numeric layouts/targets")
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    from adaptive_jigsaw.pipeline import reevaluate
    print(reevaluate(args.run_dir.resolve()))
    return 0

def main_setup(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Explicitly initialize and lock official Zolver source")
    parser.add_argument("--source-dir", default="third_party/Zolver")
    parser.add_argument("--ref", default="master", help="Git commit/tag/ref to resolve and lock")
    args = parser.parse_args(argv)
    from adaptive_jigsaw.upstream import initialize
    record = initialize(project_path(args.source_dir), args.ref)
    print("Locked Zolver commit:", record["commit"])
    return 0


def main_examples(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Four random JigShape samples through original Zolver")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--seed", type=int, default=20261101)
    parser.add_argument("--extraction-workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.extraction_workers < 1:
        parser.error("--extraction-workers must be positive")
    config = load_config(args.config, random_rotation=False)
    config["solver"]["extraction_workers"] = args.extraction_workers
    from adaptive_jigsaw.pipeline import run_examples
    run_examples(config, args.output, seed=args.seed)
    print(f"Results: {args.output.resolve()}", flush=True)
    return 0


def main_agent(argv=None):
    parser=argparse.ArgumentParser(description="Bounded Zolver speed and adaptive-gate experiment")
    parser.add_argument("--examples",required=True,type=Path)
    parser.add_argument("--config",default="configs/baseline.yaml")
    parser.add_argument("--budget-minutes",type=int,default=35)
    parser.add_argument("--upright-ablation",action="store_true")
    parser.add_argument("--extra-checks",action="store_true")
    args=parser.parse_args(argv)
    from adaptive_jigsaw.agent import AdaptiveJigsawAgent
    agent=AdaptiveJigsawAgent(load_config(args.config,random_rotation=False),args.examples,args.budget_minutes,args.upright_ablation or args.extra_checks)
    if args.extra_checks: agent.extra_checks()
    elif args.upright_ablation: agent.policy_experiment()
    else: agent.experiment()
    return 0


def main_train(argv=None):
    parser=argparse.ArgumentParser(description="Train lightweight edge weight gate from labeled candidate features")
    parser.add_argument("--pairs",required=True,type=Path)
    parser.add_argument("--source-ids",nargs="+",required=True)
    parser.add_argument("--checkpoint",default="checkpoints/adaptive_gate.json")
    parser.add_argument("--steps",type=int,default=600)
    args=parser.parse_args(argv)
    import numpy as np
    from adaptive_jigsaw.models.weight_net import train_gate
    data=dict(np.load(args.pairs))
    model=train_gate(data,project_path(args.checkpoint),args.source_ids,args.steps)
    print({key:model[key] for key in ('parameter_count','device','training_seconds','train_metrics')})
    return 0


def main_weight_experiment(argv=None):
    from adaptive_jigsaw.round_experiment import main
    return main(argv)


def main_solve_puzzle(argv=None):
    from adaptive_jigsaw.solve import main
    return main(argv)
