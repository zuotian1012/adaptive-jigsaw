"""Validate sample metadata and image decoding; does not prepare solver inputs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

from .sample_download import ROOT, local_path, verify_file


def validate_ground_truth(gt: dict) -> dict:
    grid = gt["grid_size"]
    if type(grid) is not int or grid <= 0 or gt["n_pieces"] != grid * grid:
        raise ValueError("Invalid grid or piece count")
    positions = gt["id_to_position"]
    if len(positions) != gt["n_pieces"]:
        raise ValueError("Piece ID count mismatch")
    for position in positions.values():
        if not isinstance(position, list) or len(position) != 2 or any(type(v) is not int or not 0 <= v < grid for v in position):
            raise ValueError("Invalid row/column")
    if len({tuple(p) for p in positions.values()}) != grid * grid:
        raise ValueError("Duplicate target position")
    signatures = gt["edge_signatures"]
    if set(signatures) != set(positions):
        raise ValueError("Edge signature IDs do not match position IDs")
    border_counts = {0: 0, 1: 0, 2: 0}
    for edges in signatures.values():
        if set(edges) != {"top", "right", "bottom", "left"} or any(e not in {"flat", "tab", "blank"} for e in edges.values()):
            raise ValueError("Invalid edge signature")
        count = list(edges.values()).count("flat")
        border_counts[count] = border_counts.get(count, 0) + 1
    return {"instance_id": gt["instance_id"], "grid_size": grid,
            "n_pieces": gt["n_pieces"], "unique_positions": len(positions),
            "pieces_by_flat_edge_count": border_counts,
            "rotation_labels_present": "rotation" in gt or "rotations" in gt,
            "ground_truth_fields": sorted(gt)}


def reject_duplicate_keys(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/jigshape_sample.json")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/raw/JigShape")
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        verify_file(local_path(args.data_root, entry["path"]).read_bytes(), entry)
    folder = local_path(args.data_root, f"{manifest['split']}/grid_{manifest['grid_size']}x{manifest['grid_size']}/{manifest['sample_id']}")
    gt = json.loads((folder / "ground_truth.json").read_text(encoding="utf-8"), object_pairs_hook=reject_duplicate_keys)
    report = validate_ground_truth(gt)
    if gt["instance_id"] != manifest["sample_id"] or gt["grid_size"] != manifest["grid_size"]:
        raise ValueError("Sample metadata does not match manifest")
    split_index = json.loads((args.data_root / "split_index.json").read_text(encoding="utf-8"))
    membership = [name for name, ids in split_index["splits"].items() if gt["instance_id"] in ids]
    if membership != [manifest["split"]]:
        raise ValueError(f"Unexpected split membership: {membership}")
    from PIL import Image
    report["images"] = {}
    for name in ("layout.png", "source.png"):
        with Image.open(folder / name) as im:
            im.load()
            report["images"][name] = {"width": im.width, "height": im.height,
                                      "mode": im.mode, "top_left_pixel": im.getpixel((0, 0))}
    report.update({"repo_revision": manifest["revision"], "split_membership": membership,
                   "checksum_files_verified": len(manifest["files"]),
                   "solver_ready": False, "note": "Metadata and decoding only; segmentation and piece ID mapping remain unverified."})
    out = ROOT / "runs" / ("data-inspection-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    out.mkdir(parents=True)
    (out / "inspection.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report_dir": str(out), **report}, ensure_ascii=False, indent=2))
    return 0
