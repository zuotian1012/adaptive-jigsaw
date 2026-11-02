"""Match untransformed extracted pixel masks to persistent input identities."""

from __future__ import annotations

import numpy as np


def match_pixels(pixel_sets: list[np.ndarray], labels: np.ndarray, pieces: list[dict],
                 minimum_iou: float = 0.95, ambiguity_margin: float = 0.10) -> list[dict]:
    """Match (row, col) arrays, rejecting missing, duplicated or ambiguous objects.

    Input order has no identity meaning. Call before the solver moves objects.
    Returned records follow object order only so the caller can attach IDs to
    those live objects; mask overlap, not that order, determines identity.
    """
    if not 0 < minimum_iou <= 1 or not 0 < ambiguity_margin <= 1:
        raise ValueError("Invalid matching thresholds")
    if len(pixel_sets) != len(pieces) or not pieces:
        raise ValueError("Extraction count differs from input piece count")
    ids = [p["piece_id"] for p in pieces]
    values = [p["mask_value"] for p in pieces]
    if len(set(ids)) != len(ids) or len(set(values)) != len(values) or any(v <= 0 for v in values):
        raise ValueError("Duplicate/invalid input piece identity")
    if labels.ndim != 2 or set(np.unique(labels)) != {0, *values}:
        raise ValueError("Mask labels differ from piece records")
    areas = np.array([np.count_nonzero(labels == v) for v in values])
    records, claimed = [], set()
    for index, coords in enumerate(pixel_sets):
        coords = np.asarray(coords)
        if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) == 0 or not np.issubdtype(coords.dtype, np.integer):
            raise ValueError("Expected nonempty integer (row, col) coordinates")
        if len(np.unique(coords, axis=0)) != len(coords):
            raise ValueError("Duplicate extracted pixels")
        rows, cols = coords[:, 0], coords[:, 1]
        if rows.min() < 0 or cols.min() < 0 or rows.max() >= labels.shape[0] or cols.max() >= labels.shape[1]:
            raise ValueError("Extracted coordinates outside input image")
        sampled = labels[rows, cols]
        intersections = np.array([np.count_nonzero(sampled == v) for v in values])
        ious = intersections / (len(coords) + areas - intersections)
        order = np.argsort(ious)[::-1]
        best = int(order[0])
        second = float(ious[order[1]]) if len(order) > 1 else 0.0
        if float(ious[best]) - second < ambiguity_margin:
            raise ValueError(f"Ambiguous mask match for extracted object {index}")
        if ious[best] < minimum_iou:
            raise ValueError(f"Insufficient mask IoU for extracted object {index}: {ious[best]:.6f}")
        piece_id = ids[best]
        if piece_id in claimed:
            raise ValueError(f"Multiple extracted objects map to piece {piece_id}")
        claimed.add(piece_id)
        records.append({"extraction_index": index, "piece_id": piece_id,
                        "mask_iou": float(ious[best]), "runner_up_iou": second,
                        "extracted_area_pixels": len(coords), "input_area_pixels": int(areas[best])})
    return records
