"""Freeze a training subset, download pinned inputs, verify visible ID glyphs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
from urllib.request import urlopen

import numpy as np
from PIL import Image

from .prepare import canonical, read_json, sha256
from .sample_download import ROOT, download, local_path


def select_ids(training: list[str], excluded: list[str], count: int, seed: str) -> list[str]:
    candidates = set(training)-set(excluded)
    if count < 1 or count > len(candidates):
        raise ValueError("Invalid subset size")
    return sorted(sorted(candidates, key=lambda sid: hashlib.sha256((seed+":"+sid).encode()).digest())[:count])


def save_immutable(path: Path, value: dict) -> None:
    text = canonical(value)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"Refusing to change frozen file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        file.write(text)


def glyph(rgb: np.ndarray, row: int, col: int) -> str:
    crop = rgb[173+178*row:184+178*row, 73+178*col:107+178*col]
    return hashlib.sha256(crop.tobytes()).hexdigest()


def make_templates(raw: Path) -> dict:
    reference = read_json(ROOT/"configs/jigshape_input_regions.json")
    path = local_path(raw, reference["input_path"])
    if sha256(path) != reference["input_sha256"]:
        raise ValueError("Verified label reference changed")
    rgb = np.array(Image.open(path).convert("RGB"))
    templates = {}
    for region in reference["regions"]:
        x0, y0, _, _ = region["roi_xyxy"]
        col, row = (x0-5)//178, (y0-5)//178
        templates[glyph(rgb, row, col)] = region["piece_id"]
    if len(templates) != 16:
        raise ValueError("Label templates are ambiguous")
    return {"version": "jigshape-4x4-label-sha256-v1", "reference_sha256": reference["input_sha256"],
            "image_size_wh": [724, 744], "glyph_sha256_to_id": templates}


def regions_from_image(path: Path, puzzle_id: str, templates: dict) -> dict:
    with Image.open(path) as im:
        if im.mode != "RGB" or list(im.size) != templates["image_size_wh"]:
            raise ValueError("Unsupported layout dimensions or mode")
        rgb = np.array(im)
    regions = []
    for row in range(4):
        for col in range(4):
            digest = glyph(rgb, row, col)
            if digest not in templates["glyph_sha256_to_id"]:
                raise ValueError(f"Unrecognized visible label at input slot ({row}, {col})")
            regions.append({"piece_id": templates["glyph_sha256_to_id"][digest],
                            "roi_xyxy": [5+178*col, 5+178*row, 173+178*col, 173+178*row]})
    if {r["piece_id"] for r in regions} != set(templates["glyph_sha256_to_id"].values()):
        raise ValueError("Missing or repeated input labels")
    return {"schema_version": 1, "puzzle_id": puzzle_id, "input_path": puzzle_id+"/layout.png",
            "input_sha256": sha256(path), "image_size_wh": [724, 744],
            "background_rgb": [240, 240, 240], "minimum_piece_area": 1000,
            "identity_source": {"type": "exact_visible_label_template_verification",
                                "version": templates["version"], "reference_sha256": templates["reference_sha256"],
                                "ground_truth_used": False,
                                "region_basis": "Fixed rendering slots; ID read by exact glyph match, not slot index or target position."},
            "regions": regions}


def build(count: int, seed: str, workers: int) -> Path:
    raw = ROOT/"data/raw/JigShape"
    old = read_json(ROOT/"configs/jigshape_train8.json")
    splits = read_json(raw/"split_index.json")["splits"]
    stem = f"jigshape_train{count}_seed{seed}"
    selected = select_ids(splits["train"], old["sample_ids"], count, seed)
    selection = {"sample_ids": selected, "seed": seed, "excluded_prior_development_ids": old["sample_ids"],
                 "selection": "Lowest SHA256(seed:ID) ranks from official train excluding prior 8; IDs sorted for execution.",
                 "revision": old["revision"], "split_index_sha256": sha256(raw/"split_index.json")}
    save_immutable(ROOT/"configs"/(stem+"_selection.json"), selection)
    cache = ROOT/"data/manifests"/stem
    cache.mkdir(parents=True, exist_ok=True)
    templates = make_templates(raw)
    save_immutable(ROOT/"configs/jigshape_label_templates.json", templates)

    def metadata(sid):
        target = local_path(cache, sid+".json")
        if target.exists():
            return read_json(target)["files"]
        url = f"https://huggingface.co/api/datasets/{old['repo_id']}/tree/{old['revision']}/train/grid_4x4/{sid}"
        for attempt in range(4):
            try:
                with urlopen(url, timeout=30) as response:
                    items = json.load(response)
                files = [{"path": f["path"], "size": f["size"],
                          **({"sha256": f["lfs"]["oid"]} if "lfs" in f else {"git_blob_sha1": f["oid"]})}
                         for f in items if Path(f["path"]).name in ("layout.png", "ground_truth.json")]
                if {f["path"] for f in files} != {f"train/grid_4x4/{sid}/{name}" for name in ("layout.png", "ground_truth.json")}:
                    raise ValueError("Unexpected dataset files")
                save_immutable(target, {"files": files})
                return files
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(attempt+1)

    found = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(metadata, sid): sid for sid in selected}
        for future in as_completed(pending):
            found[pending[future]] = future.result()
            if len(found) % 25 == 0 or len(found) == count:
                print(f"metadata {len(found)}/{count}", flush=True)
    manifest = {"schema_version": 1, "batch_id": stem, "repo_id": old["repo_id"],
                "revision": old["revision"], "license": old["license"], **selection,
                "split": "train", "grid_size": 4, "download_source": False,
                "solver": {"no_rotation": True, "alignment": "mask-grid", "timeout_seconds": 60, "extract_workers": 2},
                "files": [entry for sid in selected for entry in found[sid]]}
    manifest_path = ROOT/"configs"/(stem+".json")
    save_immutable(manifest_path, manifest)
    print(f"Frozen {count} samples; {sum(f['size'] for f in manifest['files'])} bytes", flush=True)
    regions_dir = ROOT/"configs"/(stem+"_regions")
    regions_dir.mkdir(exist_ok=True)

    def fetch(sid):
        receipt = download({**manifest, "files": found[sid]}, raw)
        puzzle_id = f"train/grid_4x4/{sid}"
        try:
            regions = regions_from_image(local_path(raw, puzzle_id+"/layout.png"), puzzle_id, templates)
            save_immutable(regions_dir/(sid+".json"), regions)
            return {"sample_id": sid, "regions_ready": True, "download": receipt}
        except ValueError as error:
            # Do not replace unsupported samples; missing regions become counted preparation failures.
            return {"sample_id": sid, "regions_ready": False, "error": str(error), "download": receipt}

    receipts = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(fetch, sid): sid for sid in selected}
        for future in as_completed(pending):
            receipts.append(future.result())
            if len(receipts) % 10 == 0 or len(receipts) == count:
                print(f"download/labels {len(receipts)}/{count}", flush=True)
    # Receipts contain reuse flags and are a current preparation status, not the frozen selection.
    (cache/"preparation_receipt.json").write_text(canonical({"samples": receipts}), encoding="utf-8")
    print(f"manifest: {manifest_path}\nregions: {regions_dir}", flush=True)
    return manifest_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", default="20261031")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 16 or not args.seed.isdecimal():
        parser.error("workers must be 1..16; seed must contain digits")
    build(args.count, args.seed, args.workers)
