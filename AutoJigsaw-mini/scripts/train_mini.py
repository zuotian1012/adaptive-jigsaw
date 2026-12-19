"""Train the historical CNN and context heads from a fresh initialization."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import cv2
import numpy as np
import torch

from autojigsaw.data_stream import REVISION, build_sample
from autojigsaw.network import JigsawNetwork
from autojigsaw.objectives import puzzle_loss


def training_cache(spec, cache):
    """Validate identity and save derived features only. Raw PNGs stay in memory."""
    key = json.dumps([REVISION, spec], sort_keys=True)
    path = cache / (hashlib.sha256(key.encode()).hexdigest()[:24] + ".npz")
    if not path.exists():
        sample = build_sample(spec)
        expected = spec.get("layout_sha256")
        if expected and str(sample["input_sha256"]) != expected:
            raise ValueError(f"Unexpected layout hash for {spec['source']}")
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **sample)
        temporary.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/train8.json")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=41017)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.warmup_epochs < args.epochs:
        parser.error("Use 0 <= --warmup-epochs < --epochs")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty directory")
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment")
    specs = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(specs, list) or not specs or any(spec["split"] != "train" for spec in specs):
        parser.error("--manifest must list one or more train instances")
    if len({(spec["source"], spec["grid"]) for spec in specs}) != len(specs):
        parser.error("--manifest contains duplicate instances")
    if any(spec["source"] in {row["source"] for name in ("dev48", "test96")
                             for row in json.loads((ROOT / f"data/{name}.json").read_text())}
           for spec in specs):
        parser.error("A training source also occurs in the bundled evaluation splits")

    cache = ROOT / "data/mini_cache"
    cache.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    model = JigsawNetwork().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    args.output.mkdir(parents=True, exist_ok=True)
    paths = [training_cache(spec, cache) for spec in specs]
    step = 0
    with (args.output / "train.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(args.epochs):
            order = np.random.default_rng(args.seed + epoch).permutation(len(paths))
            values = []
            for idx in order:
                with np.load(paths[idx], allow_pickle=False) as sample_file:
                    sample = dict(sample_file)
                step += 1
                rng = np.random.default_rng(np.random.SeedSequence([args.seed, step]))
                optimizer.zero_grad(set_to_none=True)
                loss, metrics = puzzle_loss(
                    model, sample, rng, context_queries=0 if epoch < args.warmup_epochs else 16
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at step {step}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
                optimizer.step()
                value = float(loss.detach())
                values.append(value)
                row = {"step": step, "source": specs[idx]["source"], "loss": value, **metrics}
                log.write(json.dumps(row, allow_nan=False) + "\n")
            print(f"Epoch {epoch+1}/{args.epochs} | device={device} | loss={np.mean(values):.4f}",
                  flush=True)

    checkpoint = {
        "network_state": {name: value.cpu() for name, value in model.state_dict().items()},
        "model_id": model.model_id,
        "initialization": "random",
        "step": step,
        "seed": args.seed,
        "data_revision": REVISION,
        "training_instances": specs,
    }
    torch.save(checkpoint, args.output / "model.pt")
    print(args.output / "model.pt", flush=True)


if __name__ == "__main__":
    main()
