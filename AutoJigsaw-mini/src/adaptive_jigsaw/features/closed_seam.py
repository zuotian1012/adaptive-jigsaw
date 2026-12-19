"""Experimental cell-local closing frontend; production uses it only as a repair."""
from adaptive_jigsaw.features.robust_seam import extract as _extract

def extract(path,grid,samples=64):
    return _extract(path,grid,samples,close=True)
