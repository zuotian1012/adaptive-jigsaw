"""Observe upstream geometry and convert its graph to image row/column axes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np


def snapshot_edges(piece) -> list[dict]:
    """Copy stable edge endpoints; call outside tentative candidate transforms."""
    return [{"direction": edge.direction.name,
             "start_xy": np.asarray(edge.shape[0]).tolist(),
             "end_xy": np.asarray(edge.shape[-1]).tolist()}
            for edge in piece.edges_]


def image_axes(edges: list[dict]) -> dict[str, tuple[int, int]]:
    """Determine graph E/N image vectors from the unmoved starting piece.

    End-point midpoints avoid tab/blank bulges. Fail instead of assuming that
    arbitrary upstream enum names correspond to physical image directions.
    """
    if len(edges) != 4 or {e["direction"] for e in edges} != {"N", "E", "S", "W"}:
        raise ValueError("Expected four different starting edge directions")
    mids = np.array([(np.array(e["start_xy"]) + e["end_xy"]) / 2 for e in edges])
    center = mids.mean(axis=0)
    axes = {}
    for edge, normal in zip(edges, mids - center):
        axis = int(np.argmax(np.abs(normal)))
        if abs(normal[axis]) < 1 or abs(normal[1-axis]) / abs(normal[axis]) > math.tan(math.radians(15)):
            raise ValueError("Starting piece does not define unambiguous cardinal image axes")
        vector = [0, 0]
        vector[axis] = 1 if normal[axis] > 0 else -1
        axes[edge["direction"]] = tuple(vector)
    if (len(set(axes.values())) != 4 or axes["S"] != tuple(-v for v in axes["N"])
            or axes["W"] != tuple(-v for v in axes["E"])):
        raise ValueError("Inconsistent starting piece axes")
    return axes


def rotation_from_edges(initial: list[dict], final: list[dict]) -> tuple[int | None, dict]:
    """Clockwise image rotation relative to input, from the same directed chords.

    Unknown if any chord is degenerate or rotations deviate >5 degrees from a
    common quarter turn. Discrete direction labels alone are not physical angles.
    """
    if len(initial) != 4 or len(final) != 4:
        return None, {"reason": "missing_edges"}
    angles = []
    for before, after in zip(initial, final):
        u = np.subtract(before["end_xy"], before["start_xy"])
        v = np.subtract(after["end_xy"], after["start_xy"])
        if min(np.linalg.norm(u), np.linalg.norm(v)) < 1:
            return None, {"reason": "degenerate_chord"}
        angles.append(math.degrees(math.atan2(float(u[0]*v[1]-u[1]*v[0]), float(np.dot(u, v)))))
    quarter = int(round(angles[0] / 90)) % 4
    residual = max(abs((angle - quarter * 90 + 180) % 360 - 180) for angle in angles)
    details = {"chord_angles_clockwise_degrees": angles, "max_quarter_turn_residual_degrees": residual}
    return (quarter if residual <= 5 else None), details


def convert_layout(raw: dict) -> tuple[list[dict], dict]:
    placements = raw["placements"]
    if not placements:
        raise ValueError("No placed pieces")
    axes = image_axes(placements[0]["final_edges"])
    result, rotations = [], {}
    for piece in placements:
        x, y = piece["upstream_xy"]
        if type(x) is not int or type(y) is not int:
            raise ValueError("Upstream graph coordinates must be integers")
        col = x * axes["E"][0] + y * axes["N"][0]
        row = x * axes["E"][1] + y * axes["N"][1]
        rotation, detail = rotation_from_edges(piece["initial_edges"], piece["final_edges"])
        result.append({"piece_id": piece["piece_id"], "row": row, "col": col,
                       "rotation_quarters": rotation})
        rotations[piece["piece_id"]] = detail
    min_row, min_col = min(p["row"] for p in result), min(p["col"] for p in result)
    for p in result:
        p["row"] -= min_row
        p["col"] -= min_col
    return result, {"graph_direction_to_image_xy": axes,
                    "normalization_translation_row_col": [-min_row, -min_col],
                    "rotation_diagnostics": rotations}


def draw_layout(pieces: list[dict], path: Path, title: str) -> None:
    from PIL import Image, ImageDraw
    if not pieces:
        return
    rows, cols = max(p["row"] for p in pieces)+1, max(p["col"] for p in pieces)+1
    if not (1 <= rows <= 64 and 1 <= cols <= 64):
        return
    image = Image.new("RGB", (max(cols*100, 300), rows*75+35), "white")
    draw = ImageDraw.Draw(image)
    draw.text((8, 8), title, fill="black")
    for p in pieces:
        x, y = p["col"]*100, p["row"]*75+30
        draw.rectangle((x+2,y+2,x+97,y+72), outline="gray")
        draw.text((x+8,y+10), "ID " + p["piece_id"], fill="black")
        draw.text((x+8,y+32), "CW quarters: " + str(p.get("rotation_quarters")), fill="black")
    image.save(path)


def run_prepared(prepared: Path, timeout: float = 180, no_rotation: bool = False,
                 alignment: str = "endpoints", extract_workers: int | None = None,
                 compact_pixels: bool = False, edge_extraction: str = "upstream") -> tuple[Path, dict]:
    """Run one sample and always retain worker failures as prediction records."""
    from adaptive_jigsaw.data.prepare import load_prepared
    from .smoke import run_isolated, write_json
    started = time.perf_counter()
    metadata, _ = load_prepared(prepared)
    validation_seconds = time.perf_counter() - started
    run_dir, result = run_isolated((prepared.parent / metadata["solver_image"]).resolve(),
                                  prepared.resolve(), timeout=timeout,
                                  prefix=("baseline-mask-frame-v1" if edge_extraction == "mask-frame-v1" else "baseline-mask-grid-v2" if alignment == "mask-grid-v2" else "baseline-mask-grid" if alignment == "mask-grid"
                                          else "baseline-fixed" if no_rotation else "baseline"),
                                  no_rotation=no_rotation, alignment=alignment, extract_workers=extract_workers, compact_pixels=compact_pixels, edge_extraction=edge_extraction)
    status = result["status"]
    failure_map = {"extract": "extraction_failed", "identity_mapping": "extraction_failed",
                   "solve": "solve_failed", "export": "export_failed",
                   "geometry_inference": "geometry_failed", "geometry_placement": "geometry_failed"}
    if status == "failed":
        status = failure_map.get(result.get("stage"), "execution_failed")
    prediction = {"schema_version": 1, "puzzle_id": metadata["puzzle_id"],
                  "method": ("zolver_fixed_orientation_mask_frame_v1" if edge_extraction == "mask-frame-v1" else "zolver_fixed_orientation_mask_grid_v2" if alignment == "mask-grid-v2" else "zolver_fixed_orientation_mask_grid" if alignment == "mask-grid"
                             else "zolver_fixed_orientation" if no_rotation else "original"),
                  "alignment_policy": alignment,
                  "edge_extraction": edge_extraction,
                  "orientation_policy": "translation_only" if no_rotation else "original_rotation_search",
                  "status": status, "pieces": [], "error": result.get("error"),
                  "prepared_sha256": hashlib.sha256(prepared.read_bytes()).hexdigest(),
                  "timing_seconds": {**result.get("timing_seconds", {}), "isolated_process_total": result["parent_total_seconds"],
                                     "prepared_validation": validation_seconds},
                  "timing_scope": "Prepared input validation through prediction conversion, excluding prior preprocessing, evaluation, and final prediction JSON write."}
    conversion_started = time.perf_counter()
    if status == "ok":
        try:
            raw = json.loads((run_dir / "upstream_layout.json").read_text(encoding="utf-8"))
            prediction["pieces"], diagnostics = convert_layout(raw)
            write_json(run_dir / "coordinate_conversion.json", diagnostics)
            draw_layout(prediction["pieces"], run_dir / "id_layout.png", "Prediction in input-image axes")
        except Exception as error:
            prediction.update(status="export_failed", error=str(error), pieces=[])
    prediction["timing_seconds"]["prediction_export"] = time.perf_counter() - conversion_started
    prediction["timing_seconds"]["total"] = time.perf_counter() - started
    write_json(run_dir / "predictions.json", prediction)
    return run_dir, prediction


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one prepared sample with original Zolver scoring")
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--no-rotation", action="store_true", help="Fixed input orientation; translations only")
    parser.add_argument("--alignment", choices=("endpoints", "mask-grid", "mask-grid-v2"), default="endpoints")
    parser.add_argument("--extract-workers", type=int)
    parser.add_argument("--compact-pixels", action="store_true")
    parser.add_argument("--edge-extraction", choices=("upstream", "mask-frame-v1"), default="upstream")
    args = parser.parse_args(argv)
    run_dir, prediction = run_prepared(args.prepared, args.timeout, args.no_rotation, args.alignment, args.extract_workers, args.compact_pixels, args.edge_extraction)
    print(json.dumps({"run_dir": str(run_dir), "status": prediction["status"],
                      "predicted_pieces": len(prediction["pieces"])}, ensure_ascii=False, indent=2))
    return 0 if prediction["status"] == "ok" else 1
