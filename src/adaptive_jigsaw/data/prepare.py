"""Prepare a pinned layout from input-only, manually verified piece regions.

Regions use half-open [x0, y0, x1, y1] image coordinates. Pixels are never
rescaled or rotated. Only border-connected exact background is removed inside
each region; enclosed background-colored texture is retained. This is a
single-sample adapter, not an automatic layout/OCR system.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .inspect_sample import reject_duplicate_keys
from .sample_download import ROOT, local_path

VERSION = "jigshape-input-regions-v1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicate_keys)


def validate_regions(config: dict, shape: tuple[int, ...]) -> None:
    allowed = {"schema_version", "puzzle_id", "input_path", "input_sha256", "image_size_wh",
               "background_rgb", "minimum_piece_area", "identity_source", "regions"}
    if set(config) != allowed or config["schema_version"] != 1:
        raise ValueError("Unsupported input-region schema or unexpected fields")
    if list(shape) != [config["image_size_wh"][1], config["image_size_wh"][0], 3]:
        raise ValueError("Image dimensions or channels differ from the pinned layout")
    background = config["background_rgb"]
    if len(background) != 3 or any(type(v) is not int or not 0 <= v <= 255 for v in background):
        raise ValueError("Invalid background RGB")
    if type(config["minimum_piece_area"]) is not int or config["minimum_piece_area"] <= 0:
        raise ValueError("minimum_piece_area must be positive")
    regions = config["regions"]
    if not isinstance(regions, list) or not 1 <= len(regions) < 65535:
        raise ValueError("Invalid region count")
    seen = set()
    occupied = np.zeros(shape[:2], dtype=bool)
    for item in regions:
        if set(item) != {"piece_id", "roi_xyxy"}:
            raise ValueError("Unexpected region fields")
        piece_id = item["piece_id"]
        if not isinstance(piece_id, str) or not piece_id or piece_id in seen:
            raise ValueError(f"Missing or duplicate piece ID: {piece_id!r}")
        seen.add(piece_id)
        box = item["roi_xyxy"]
        if len(box) != 4 or any(type(v) is not int for v in box):
            raise ValueError(f"Invalid ROI: {piece_id}")
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= shape[1] and 0 <= y0 < y1 <= shape[0]):
            raise ValueError(f"ROI outside image: {piece_id}")
        if occupied[y0:y1, x0:x1].any():
            raise ValueError(f"Overlapping input regions: {piece_id}")
        occupied[y0:y1, x0:x1] = True


def segment_region(rgb: np.ndarray, background: list[int], minimum_area: int) -> np.ndarray:
    """Return a boolean mask; reject empty, clipped or multiple-component ROIs."""
    matching = np.all(rgb == background, axis=2).astype(np.uint8)
    if not (matching[0].all() and matching[-1].all()
            and matching[:, 0].all() and matching[:, -1].all()):
        raise ValueError("Foreground touches ROI border; possible clipping or text contamination")
    cv2.floodFill(matching, None, (0, 0), 2, flags=4)
    mask = matching != 2
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count != 2:
        raise ValueError(f"Expected one foreground component, found {count - 1}")
    if stats[1, cv2.CC_STAT_AREA] < minimum_area:
        raise ValueError("Foreground too small; possible label-only or damaged input")
    return mask


def prepare_pixels(rgb: np.ndarray, config: dict) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Pure preparation; accepts no source image or solution labels."""
    if rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB input")
    validate_regions(config, rgb.shape)
    labels = np.zeros(rgb.shape[:2], dtype=np.uint16)
    pieces = []
    for value, item in enumerate(config["regions"], start=1):
        x0, y0, x1, y1 = item["roi_xyxy"]
        try:
            mask = segment_region(rgb[y0:y1, x0:x1], config["background_rgb"], config["minimum_piece_area"])
        except ValueError as error:
            raise ValueError(f"Piece {item['piece_id']}: {error}") from error
        labels[y0:y1, x0:x1][mask] = value
        ys, xs = np.nonzero(mask)
        bbox = [int(xs.min()) + x0, int(ys.min()) + y0,
                int(xs.max()) + x0 + 1, int(ys.max()) + y0 + 1]
        pieces.append({"piece_id": item["piece_id"], "mask_value": value,
                       "input_roi_xyxy": item["roi_xyxy"], "input_bbox_xyxy": bbox,
                       "prepared_bbox_xyxy": bbox, "area_pixels": int(mask.sum())})
    prepared = np.full_like(rgb, 255)
    prepared[labels != 0] = rgb[labels != 0]
    return prepared, labels, pieces


def draw_overlay(rgb: np.ndarray, labels: np.ndarray, pieces: list[dict]) -> Image.Image:
    """Diagnostic image only. It must never be supplied to the solver."""
    result = Image.fromarray(rgb)
    drawing = ImageDraw.Draw(result)
    for piece in pieces:
        binary = (labels == piece["mask_value"]).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            points = [tuple(map(int, p)) for p in contour[:, 0]]
            drawing.line(points + points[:1], fill=(0, 190, 255), width=2)
        x0, y0, x1, y1 = piece["input_roi_xyxy"]
        label = "ID " + piece["piece_id"]
        tx, ty = x0 + 2, y0 + 2
        drawing.rectangle(drawing.textbbox((tx, ty), label), fill="white")
        drawing.text((tx, ty), label, fill="black")
    return result


def load_prepared(path: Path) -> tuple[dict, np.ndarray]:
    """Verify all stored artifacts, then return metadata and indexed input masks."""
    metadata = read_json(path)
    if metadata["schema_version"] != 1 or metadata["preprocessing_version"] != VERSION:
        raise ValueError("Unsupported prepared sample")
    for entry in metadata["files"]:
        file = local_path(path.parent, entry["path"])
        if file.stat().st_size != entry["size"] or sha256(file) != entry["sha256"]:
            raise ValueError(f"Prepared artifact checksum mismatch: {file}")
    with Image.open(path.parent / "piece_labels.png") as im:
        labels = np.array(im)
    pieces = metadata["pieces"]
    values = [p["mask_value"] for p in pieces]
    ids = [p["piece_id"] for p in pieces]
    if len(set(ids)) != len(ids) or len(set(values)) != len(values) or 0 in values:
        raise ValueError("Duplicate or invalid prepared piece identity")
    if set(np.unique(labels)) != {0, *values}:
        raise ValueError("Stored mask identities differ from metadata")
    if [labels.shape[1], labels.shape[0]] != metadata["image_size_wh"]:
        raise ValueError("Stored mask dimensions differ from metadata")
    for piece in pieces:
        if np.count_nonzero(labels == piece["mask_value"]) != piece["area_pixels"]:
            raise ValueError("Stored mask area differs from metadata")
    return metadata, labels


def prepare_sample(config_path: Path, data_root: Path, output: Path | None = None) -> Path:
    config = read_json(config_path)
    source_path = local_path(data_root, config["input_path"])
    if sha256(source_path) != config["input_sha256"]:
        raise ValueError("Input checksum differs from the manually verified layout")
    with Image.open(source_path) as im:
        if im.mode != "RGB":
            raise ValueError("Only RGB input has been validated")
        rgb = np.array(im)
    prepared, labels, pieces = prepare_pixels(rgb, config)
    fingerprint = hashlib.sha256(canonical({"config": config, "version": VERSION,
                                            "implementation_sha256": sha256(Path(__file__))}).encode()).hexdigest()
    if output is None:
        output = ROOT / "data/prepared/JigShape" / fingerprint[:16]
    output = output.resolve()
    metadata = {"schema_version": 1, "preprocessing_version": VERSION,
                "fingerprint": fingerprint, "puzzle_id": config["puzzle_id"],
                "input_path": config["input_path"], "input_sha256": config["input_sha256"],
                "input_regions_sha256": sha256(config_path), "identity_source": config["identity_source"],
                "image_size_wh": config["image_size_wh"], "solver_image": "input.png",
                "transform": {"type": "identity", "scale_xy": [1, 1], "translation_xy": [0, 0], "rotation_degrees": 0},
                "mask_file": "piece_labels.png", "pieces": pieces,
                "checks": {"piece_count": len(pieces), "foreground_pixels": int(np.count_nonzero(labels)),
                           "foreground_changed_pixels": int(np.count_nonzero(np.any(prepared != rgb, axis=2) & (labels != 0))),
                           "outside_foreground_is_white": bool(np.all(prepared[labels == 0] == 255))},
                "versions": {"numpy": np.__version__, "opencv": cv2.__version__, "pillow": Image.__version__}}
    if output.exists():
        stored, stored_labels = load_prepared(output / "sample.json")
        if any(stored.get(key) != value for key, value in metadata.items()):
            raise ValueError("Existing prepared sample has different provenance; refusing overwrite")
        with Image.open(output / "input.png") as im:
            if not np.array_equal(np.array(im), prepared) or not np.array_equal(stored_labels, labels):
                raise ValueError("Existing prepared pixels are not reproducible")
        return output / "sample.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output.parent) as temp:
        stage = Path(temp) / "sample"
        stage.mkdir()
        Image.fromarray(prepared).save(stage / "input.png")
        Image.fromarray(labels).save(stage / "piece_labels.png")
        Image.fromarray((labels != 0).astype(np.uint8) * 255).save(stage / "foreground_mask.png")
        draw_overlay(rgb, labels, pieces).save(stage / "input_ids.png")
        draw_overlay(prepared, labels, pieces).save(stage / "prepared_ids.png")
        (stage / "input_regions.json").write_text(canonical(config), encoding="utf-8")
        metadata["files"] = [{"path": p.name, "size": p.stat().st_size, "sha256": sha256(p)}
                             for p in sorted(stage.iterdir())]
        (stage / "sample.json").write_text(canonical(metadata), encoding="utf-8")
        stage.rename(output)
    return output / "sample.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regions", type=Path, default=ROOT / "configs/jigshape_input_regions.json")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/raw/JigShape")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    path = prepare_sample(args.regions, args.data_root, args.output)
    metadata, _ = load_prepared(path)
    print(canonical({"prepared_sample": str(path), **metadata["checks"]}))
    return 0
