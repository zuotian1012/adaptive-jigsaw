"""Exact background extraction with geometry-triggered cell-local mask repair."""
import time
import numpy as np
from adaptive_jigsaw.features.robust_seam import extract as basic_extract
from adaptive_jigsaw.features.seam import refine_types
VERSION='seam-reliable-v1'

def extract(path,grid,samples=64):
    started=time.perf_counter();data=basic_extract(path,grid,samples);typical=float(np.median(data['lengths']));error=np.abs(data['lengths']-typical).max(1);bad=error>5;repaired=[]
    if bad.any():
        try:
            closed=basic_extract(path,grid,samples,close=True);new_error=np.abs(closed['lengths']-typical).max(1)
            repaired=np.flatnonzero(bad&(new_error<error)&(new_error<=5)).tolist()
            for key in ['strips','kinds','curves','lengths']:data[key][repaired]=closed[key][repaired]
        except ValueError:
            # Closing is optional: keep the original input extraction when it cannot preserve cells.
            pass
    data=refine_types(data);data['repaired_piece_ids']=np.asarray(repaired,dtype=int);data['extraction_seconds']=np.array(time.perf_counter()-started)
    return data
