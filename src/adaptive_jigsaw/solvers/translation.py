"""Verify exact translation of contours and colored pixels, without ground truth."""

import numpy as np


def snapshot_piece(piece):
    return {"pixels": {xy: np.array(color, copy=True) for xy, color in piece.pixels.items()},
            "shapes": [e.shape.copy() for e in piece.edges_],
            "directions": [e.direction for e in piece.edges_]}


def verify_translation(before, piece):
    old, new = before["pixels"], piece.pixels
    old_origin = np.min(list(old), axis=0)
    new_origin = np.min(list(new), axis=0)
    delta = new_origin - old_origin
    if not np.equal(delta, np.rint(delta)).all() or len(old) != len(new):
        raise ValueError("Translation changed pixel count or left the integer grid")
    dr, dc = map(int, delta)
    for (r, c), color in old.items():
        if (r+dr, c+dc) not in new or not np.array_equal(color, new[r+dr, c+dc]):
            raise ValueError("Piece pixels changed beyond a translation")
    if before["directions"] != [e.direction for e in piece.edges_]:
        raise ValueError("Piece edge directions changed")
    for shape, edge in zip(before["shapes"], piece.edges_):
        if not np.array_equal(shape + (dc, dr), edge.shape):
            raise ValueError("Contour changed or differs from pixel translation")
    return {"translation_row_col": [dr, dc], "pixel_count": len(old),
            "pixels_and_contours_preserved": True, "rotation_degrees": 0}
