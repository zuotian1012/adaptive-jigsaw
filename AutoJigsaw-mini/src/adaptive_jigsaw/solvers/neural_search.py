"""Constraint-aware Zolver extension with agreement-triggered search budget."""
import time
import numpy as np
from adaptive_jigsaw.features.seam import cost_tensor
from adaptive_jigsaw.neural_experiment import predict,baseline
from adaptive_jigsaw.solvers.table_zolver import solve
from adaptive_jigsaw.solvers.confidence import relative_costs,beam_solve
from adaptive_jigsaw.solvers.constraint_search import constraint_solve
from adaptive_jigsaw.solvers.neural_zolver import board_energy
from adaptive_jigsaw.solvers.local_repair import improve


def canonical(pieces):
    minr=min(p['row'] for p in pieces);minc=min(p['col'] for p in pieces)
    return tuple(sorted((p['piece_id'],p['row']-minr,p['col']-minc,p['rotation_quarters']) for p in pieces))


def enhanced(data,checkpoint=None):
    started=time.perf_counter();x=data['x'];ids=data['identities'];n=len(data['kinds'])
    values=-predict(x,checkpoint) if checkpoint else baseline(x,'color')
    raw=cost_tensor(ids,values,n);relative=relative_costs(raw,1. if checkpoint else .03)
    soft=cost_tensor(ids,np.logaddexp(0,values),n) if checkpoint else raw
    candidates=[]
    for tag,c in [('zolver_direct',soft),('zolver_relative',relative)]:
        r=solve(data,c);r['variant']=tag;candidates.append(r)
    r=constraint_solve(data['kinds'],relative);r['variant']='constraint';candidates.append(r)
    def legal():return [r for r in candidates if r['status']=='ok' and np.isfinite(board_energy(r['pieces'],raw))]
    before=legal();signatures=[canonical(r['pieces']) for r in before];agree=len(signatures)>len(set(signatures))
    if not agree:
        for fixed in [True,False]:
            r=beam_solve(data['kinds'],relative,width=32,branch=8,seconds=8,fixed_order=fixed);r['variant']='beam_fixed' if fixed else 'beam_confidence';candidates.append(r)
    if checkpoint:
        r=solve(data,relative_costs(cost_tensor(ids,baseline(x,'color'),n),.03));r['variant']='color_zolver';candidates.append(r)
    available=legal()
    if available:
        result=dict(min(available,key=lambda r:board_energy(r['pieces'],raw)))
        fixed=improve(result['pieces'],raw,data['kinds'],max_passes=8);result['pieces']=fixed['pieces'];result['repair']=dict(swaps=fixed['swaps'],seconds=fixed['seconds']);result['energy']=board_energy(result['pieces'],raw)
    else:result=dict(max(candidates,key=lambda r:(r['status']=='ok',len(r['pieces']))))
    result['attempts']=[dict(variant=r['variant'],status=r['status'],seconds=r['solve_seconds'],legal=bool(np.isfinite(board_energy(r['pieces'],raw)))) for r in candidates]
    result['agreement_skipped_beam']=agree;result['solve_seconds']=time.perf_counter()-started
    return result
