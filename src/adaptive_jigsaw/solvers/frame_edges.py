"""Fixed-axis four-edge extraction from the input silhouette's body frame.

No puzzle IDs, target positions, source image, or ground truth are consumed.
The actual contour and upstream color sampler are retained, including tabs.
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import infer_frame

VERSION = "mask-frame-v1"
CORNER_TOLERANCE = 2 ** 0.5
FLAT_TOLERANCE = 1


def split_frame_edges(contour: np.ndarray) -> dict:
    """Return four contour arcs with shared corner endpoints and physical types.

    Preserve the contour's traversal direction and order of corner occurrence.
    Refuse unsupported geometry instead of falling back to free-angle search.
    """
    points = np.asarray(contour).reshape(-1, 2)
    if len(points) < 8 or not np.equal(points, np.rint(points)).all():
        raise ValueError("Frame edges require an integer closed contour")
    points = points.astype(np.int32)
    low, high = points.min(axis=0), points.max(axis=0)
    width, height = high-low+1
    if width*height > 25_000_000:
        raise ValueError("Contour frame too large")
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(mask, [(points-low).reshape(-1, 1, 2)], 0, 1, -1)
    frame = infer_frame(np.argwhere(mask)+low[::-1], minimum_support=1/3)
    left, top, right, bottom = frame["bounds_xyxy_inclusive"]
    corners = np.array([[left, top], [left, bottom], [right, bottom], [right, top]])
    squared = ((points[:, None, :].astype(np.int64)-corners[None, :, :])**2).sum(axis=2)
    indices = squared.argmin(axis=0)
    distances = np.sqrt(squared[indices, np.arange(4)])
    if len(set(indices)) != 4 or np.any(distances > CORNER_TOLERANCE + 1e-9):
        raise ValueError("Contour does not contain the four inferred body corners")
    order = np.argsort(indices)
    arcs, types, sides = [], [], []
    for j, corner in enumerate(order):
        next_corner = order[(j+1) % 4]
        a, b = int(indices[corner]), int(indices[next_corner])
        arc = points[a:b+1] if b > a else np.concatenate((points[a:], points[:b+1]))
        pair = frozenset((int(corner), int(next_corner)))
        if pair == frozenset((0, 1)):
            side, deviation = "W", left-arc[:, 0]
        elif pair == frozenset((1, 2)):
            side, deviation = "S", arc[:, 1]-bottom
        elif pair == frozenset((2, 3)):
            side, deviation = "E", arc[:, 0]-right
        elif pair == frozenset((3, 0)):
            side, deviation = "N", top-arc[:, 1]
        else:
            raise ValueError("Body corners do not follow the contour cyclic order")
        outward, inward = deviation.max() > FLAT_TOLERANCE, deviation.min() < -FLAT_TOLERANCE
        if outward and inward:
            raise ValueError("A body side has both significant inward and outward excursions")
        types.append("HEAD" if outward else "HOLE" if inward else "BORDER")
        sides.append(side)
        arcs.append(arc.copy())
    return {"frame": frame, "corner_indices": indices[order], "edges": arcs,
            "edge_types": types, "directions": sides, "corner_distances": distances}


def frame_corner_signature(contour: np.ndarray, green: bool = False):
    """Drop-in opt-in replacement for Zolver's free-angle signature search."""
    if green:
        raise ValueError("Mask-frame extraction is for fixed-axis generated input")
    from Puzzle.Enums import TypeEdge
    result = split_frame_edges(contour)
    return result["corner_indices"], result["edges"], [TypeEdge[t] for t in result["edge_types"]]
