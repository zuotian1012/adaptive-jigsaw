"""Optional value-preserving storage adapter for upstream RGB pixel views."""

from functools import wraps
import numpy as np


def compact_piece_factory(piece_type):
    """Detach 3-byte RGB values from full-image backing arrays before storage.

    Upstream retains one full canvas per piece through tiny NumPy views. The
    resulting objects still have the original type, order, keys and RGB values.
    """
    @wraps(piece_type)
    def construct(edges, pixels):
        for xy, color in pixels.items():
            pixels[xy] = np.array(color, copy=True)
        return piece_type(edges, pixels)
    return construct
