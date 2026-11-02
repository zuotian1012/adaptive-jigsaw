"""Mask-based raster placement for fixed-orientation, equal-cell cut puzzles.

This stage consumes the predicted graph, never target positions or source images.
It does not repair the upstream edge segmentation or alter matching scores.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .translation import verify_translation

VERSION = "mask-grid-v1"


def infer_frame(pixels, minimum_support: float = 0.5) -> dict:
    """Infer inclusive body bounds from dominant scanline extrema, excluding tabs.

    Require a unique mode, >=50% scanline support, and >=2x the runner-up.
    Unsupported silhouettes fail explicitly rather than use a guessed grid.
    """
    if not 0 < minimum_support <= 1:
        raise ValueError("Invalid minimum scanline support")
    coords = np.asarray(list(pixels))
    if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) < 4:
        raise ValueError("Mask needs at least four row/column pixels")
    if not np.isfinite(coords).all() or not np.equal(coords, np.rint(coords)).all():
        raise ValueError("Mask coordinates must be finite integers")
    y, x = coords.astype(np.int64).T
    bounds, support = [], []
    for coordinate, scanline in [(x, y), (y, x)]:
        groups = [coordinate[scanline == v] for v in np.unique(scanline)]
        for minimum in [True, False]:
            counts = Counter(int(g.min() if minimum else g.max()) for g in groups)
            ranked = counts.most_common()
            value, count = ranked[0]
            second = ranked[1][1] if len(ranked) > 1 else 0
            if count < minimum_support * len(groups) or count <= second or count < 2 * second:
                raise ValueError("Mask lacks a dominant axis-aligned body boundary")
            bounds.append(value)
            support.append({"count": count, "scanlines": len(groups), "runner_up": second})
    left, right, top, bottom = bounds
    if right <= left or bottom <= top:
        raise ValueError("Degenerate mask body frame")
    return {"bounds_xyxy_inclusive": [left, top, right, bottom],
            "cell_size_wh": [right-left+1, bottom-top+1],
            "support_left_right_top_bottom": support}


def frame_for_alignment(pixels, alignment: str) -> dict:
    if alignment not in ("mask-grid", "mask-grid-v2"):
        raise ValueError("Unsupported mask-grid version")
    return infer_frame(pixels, minimum_support=1/3 if alignment == "mask-grid-v2" else 0.5)


def version_for_alignment(alignment: str) -> str:
    return "mask-grid-v2" if alignment == "mask-grid-v2" else VERSION


def common_cell(frames: dict) -> tuple[int, int]:
    sizes = {tuple(f["cell_size_wh"]) for f in frames.values()}
    if len(sizes) != 1:
        raise ValueError("Mask-grid placement requires identical inferred cell sizes")
    return next(iter(sizes))


def coverage(pieces, origin_xy: tuple[int, int], size_wh: tuple[int, int]):
    """Count geometry occupancy, independent of pixel color (white is not a hole)."""
    width, height = size_wh
    if min(width, height) <= 0 or width * height > 25_000_000:
        raise ValueError("Invalid or excessively large predicted raster frame")
    counts = np.zeros((height, width), dtype=np.int32)
    outside = total = 0
    for piece in pieces:
        coords = np.array(list(piece.pixels), dtype=np.int64)
        y, x = coords[:, 0]-origin_xy[1], coords[:, 1]-origin_xy[0]
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        np.add.at(counts, (y[inside], x[inside]), 1)
        outside += int((~inside).sum())
        total += len(coords)
    return {"frame_origin_xy": list(map(int, origin_xy)), "frame_size_wh": [width, height],
            "empty_pixels": int((counts == 0).sum()),
            "overlap_pixels": int((counts > 1).sum()),
            "excess_occupancy": int(np.maximum(counts-1, 0).sum()),
            "outside_pixel_instances": outside, "input_pixel_instances": total}, counts


def draw_coverage(counts: np.ndarray, path: Path) -> None:
    rgb = np.full((*counts.shape, 3), (218, 225, 231), dtype=np.uint8)
    rgb[counts == 0] = (240, 55, 55)
    rgb[counts > 1] = (152, 65, 211)
    Image.fromarray(rgb).save(path)


def draw_reconstruction(pieces, path: Path) -> None:
    """Save the uncorrected raster for comparison, including outside pixels."""
    import cv2
    coords = np.array([xy for p in pieces for xy in p.pixels], dtype=np.int64)
    lower, upper = coords.min(axis=0), coords.max(axis=0)
    size = upper-lower+1
    if int(size[0])*int(size[1]) > 25_000_000:
        raise ValueError("Raster is too large")
    canvas = np.full((*map(int, size), 3), 255, dtype=np.uint8)
    for p in pieces:
        for xy, color in p.pixels.items():
            r, c = np.array(xy)-lower
            canvas[r, c] = color
    if not cv2.imwrite(str(path), canvas):
        raise OSError("Could not save reconstruction")


def draw_input_geometry(image_path: Path, pieces, frames: dict, ids: dict, path: Path) -> list[dict]:
    """Overlay inferred body frames, upstream chords/endpoints and input identities."""
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    diagnostics = []
    for index, p in enumerate(pieces):
        left, top, right, bottom = frames[p]["bounds_xyxy_inclusive"]
        corners = np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
        draw.rectangle((left, top, right, bottom), outline="#00e890", width=2)
        errors = []
        for edge in p.edges_:
            a, b = tuple(map(int, edge.shape[0])), tuple(map(int, edge.shape[-1]))
            draw.line((a, b), fill="#ff5959", width=2)
            draw.ellipse((a[0]-3, a[1]-3, a[0]+3, a[1]+3), fill="#ffe500")
            for endpoint in (a, b):
                errors.append(float(np.linalg.norm(corners-endpoint, axis=1).min()))
        label = ids.get(p, str(index))
        draw.text((left+3, top+3), f"ID {label}", fill="white", stroke_width=1, stroke_fill="black")
        diagnostics.append({"piece_id": label, **frames[p],
                            "upstream_endpoint_distance_to_nearest_body_corner": errors,
                            "max_endpoint_distance_pixels": max(errors)})
    image.save(path)
    return diagnostics


def place_on_mask_grid(puzzle, initial: dict, frames: dict, ids: dict, run_dir: Path,
                       version: str = VERSION) -> dict:
    """Translate actual solver objects onto their predicted grid using input masks.

    No scoring/candidate/ID/grid-coordinate changes. All transformations are
    validated before mutation; graph axes must already be physical E/right,N/up.
    """
    width, height = common_cell(frames)
    placements = puzzle.connected_directions
    if (puzzle.allow_rotation or len(placements) != len(puzzle.pieces_)
            or {p for _, p in placements} != set(puzzle.pieces_)
            or len({tuple(xy) for xy, _ in placements}) != len(placements)):
        raise ValueError("Mask-grid placement requires a complete unique fixed-orientation graph")
    if any(type(v) is not int for xy, _ in placements for v in xy):
        raise ValueError("Graph coordinates must be integers")
    min_x = min(xy[0] for xy, _ in placements)
    max_x = max(xy[0] for xy, _ in placements)
    min_y = min(xy[1] for xy, _ in placements)
    max_y = max(xy[1] for xy, _ in placements)
    frame_size = ((max_x-min_x+1)*width, (max_y-min_y+1)*height)
    transforms = []
    for (x, y), p in placements:
        audit = verify_translation(initial[p], p)
        dr, dc = audit["translation_row_col"]
        left, top, _, _ = frames[p]["bounds_xyxy_inclusive"]
        target_x, target_y = (x-min_x)*width, (max_y-y)*height
        current_x, current_y = left+dc, top+dr
        transforms.append((p, target_x-current_x, target_y-current_y,
                           current_x-target_x, current_y-target_y))
    # Anchor the pre-correction comparison frame on the same starting piece.
    origin = transforms[0][3:5]
    before, counts = coverage(puzzle.pieces_, origin, frame_size)
    draw_coverage(counts, run_dir / "coverage_before.png")
    details = []
    for p, dx, dy, _, _ in transforms:
        p.translate(dy, dx)
        for edge in p.edges_:
            edge.shape += (dx, dy)
        details.append({"piece_id": ids.get(p), "correction_row_col": [int(dy), int(dx)],
                        **verify_translation(initial[p], p)})
    after, counts = coverage(puzzle.pieces_, (0, 0), frame_size)
    draw_coverage(counts, run_dir / "coverage_after.png")
    return {"version": version, "cell_size_wh": [width, height],
            "graph_changed": False, "ground_truth_used": False,
            "before": before, "after": after, "pieces": details,
            "coverage_legend": {"red": "empty", "purple": "overlap", "gray": "exactly one"}}
