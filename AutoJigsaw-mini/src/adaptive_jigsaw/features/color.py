"""Cached immutable Lab descriptors and fused CPU distance; no fast-math."""
import math
import numpy as np
from numba import njit

@njit(cache=True)
def color_distance(a, b):
    maximum = max(len(a), len(b))
    t1, t2 = len(a) / maximum, len(b) / maximum
    total = 0.0
    for i in range(maximum):
        x, y = a[int(t1*i)], b[int(t2*i)]
        total += np.sqrt((x[0]-y[0])**2 + (x[1]-y[1])**2 + (x[2]-y[2])**2)
    return total

@njit(cache=True)
def rotate_points(shape, angle, ox, oy):
    for i in range(len(shape)):
        px, py = shape[i, 0], shape[i, 1]
        shape[i, 0] = ox + math.cos(angle)*(px-ox) - math.sin(angle)*(py-oy)
        shape[i, 1] = oy + math.sin(angle)*(px-ox) + math.cos(angle)*(py-oy)
