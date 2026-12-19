"""Deterministic segmentation/quarter turns; no target positions are accepted."""
from __future__ import annotations
import hashlib
from pathlib import Path
import shutil
from adaptive_jigsaw.common import file_hash, read_json, write_json

VERSION = 1

def prepare_sample(layout: Path, output: Path, grid: int, options: dict, seed: int) -> dict:
    import cv2
    import numpy as np
    from PIL import Image
    image = np.asarray(Image.open(layout).convert("RGB"))
    height, width = image.shape[:2]
    delta = np.max(np.abs(image.astype(np.int16) - image[0, 0].astype(np.int16)), axis=2)
    binary = (delta > options["background_threshold"]).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > options["min_piece_area"]]
    if len(contours) != grid * grid:
        raise ValueError(f"Expected {grid * grid} pieces, found {len(contours)} in {layout}")
    source_mask = np.zeros((height, width), np.uint8)
    records = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        row, col = int((y + h / 2) / height * grid), int((x + w / 2) / width * grid)
        if not (0 <= row < grid and 0 <= col < grid):
            raise ValueError("Contour is outside the input display grid")
        records.append({"piece_id": str(row * grid + col), "bbox": [x, y, w, h], "contour": contour})
        cv2.drawContours(source_mask, [contour], -1, 255, -1)
    if {r["piece_id"] for r in records} != {str(i) for i in range(grid * grid)}:
        raise ValueError("Ambiguous piece-to-input-cell identity mapping")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / ".prepared_owner.json", {"owner": "adaptive-jigsaw-prepare-v1"})
    pixels = np.full_like(image, 255)
    labels = np.zeros((height, width), np.uint16)
    augmentation = {}
    source_sha = file_hash(layout)
    if options["random_rotation"]:
        side = max(max(r["bbox"][2:]) for r in records) + 16
        pixels = np.full((grid * side, grid * side, 3), 255, np.uint8)
        labels = np.zeros((grid * side, grid * side), np.uint16)
    for record in records:
        ident = record["piece_id"]
        x, y, w, h = record["bbox"]
        own_mask = np.zeros((height, width), np.uint8)
        cv2.drawContours(own_mask, [record["contour"]], -1, 255, -1)
        q = 0
        if options["random_rotation"]:
            token = f"{seed}:{source_sha}:{ident}".encode("utf-8")
            q = hashlib.sha256(token).digest()[0] % 4
            patch = np.rot90(image[y:y+h, x:x+w], -q).copy()
            pmask = np.rot90(own_mask[y:y+h, x:x+w] > 0, -q).copy()
            row, col = divmod(int(ident), grid)
            ph, pw = pmask.shape
            tx, ty = col * side + (side - pw) // 2, row * side + (side - ph) // 2
            pixels[ty:ty+ph, tx:tx+pw][pmask] = patch[pmask]
            labels[ty:ty+ph, tx:tx+pw][pmask] = int(ident) + 1
            record["prepared_bbox"] = [tx, ty, pw, ph]
        else:
            keep = own_mask > 0
            pixels[keep] = image[keep]
            labels[keep] = int(ident) + 1
            record["prepared_bbox"] = [x, y, w, h]
        augmentation[ident] = {"input_rotation_quarters": q, "restore_rotation_quarters": (-q) % 4}
        del record["contour"]
    Image.fromarray(pixels).save(output / "prepared.png")
    Image.fromarray(labels).save(output / "labels.png")
    mapping = {"schema_version": VERSION, "grid_size": grid, "pieces": sorted(records, key=lambda r: int(r["piece_id"]))}
    write_json(output / "mapping.json", mapping)
    # This file is evaluation-only; it is never passed to the native worker.
    write_json(output / "augmentation.json", augmentation)
    report = {"schema_version": VERSION, "source_sha256": source_sha, "piece_count": len(records),
              "random_rotation": options["random_rotation"], "seed": seed, "resized": False,
              "retained_pixels_unchanged": bool(np.array_equal(pixels[source_mask > 0], image[source_mask > 0]))
              if not options["random_rotation"] else None,
              "prepared_sha256": file_hash(output / "prepared.png")}
    write_json(output / "preprocessing.json", report)
    return report

def cleanup_prepared(directory: Path, prepared_root: Path) -> None:
    target = directory.resolve()
    if target == prepared_root.resolve() or not target.is_relative_to(prepared_root.resolve()) or target.is_symlink():
        raise ValueError("Prepared cache is outside designated directory")
    marker = target / ".prepared_owner.json"
    if not marker.exists() or read_json(marker).get("owner") != "adaptive-jigsaw-prepare-v1":
        raise ValueError("Prepared cache ownership check failed")
    allowed = {".prepared_owner.json", "prepared.png", "labels.png", "mapping.json", "augmentation.json", "preprocessing.json"}
    if any(p.is_dir() or p.name not in allowed for p in target.iterdir()):
        raise ValueError("Prepared cache contains unexpected files; refusing cleanup")
    shutil.rmtree(target)
