"""Learned seam scores + Zolver assembly + optional input-only bounded repair."""
import time
import numpy as np
from adaptive_jigsaw.features.seam import cost_tensor
from adaptive_jigsaw.neural_experiment import predict,baseline
from adaptive_jigsaw.solvers.table_zolver import solve
from adaptive_jigsaw.solvers.confidence import relative_costs,beam_solve
from adaptive_jigsaw.solvers.local_repair import improve

def board_energy(pieces,costs):
    n=costs.shape[1];g=int(n**.5)
    if len(pieces)!=n:return float('inf')
    minr=min(p['row'] for p in pieces);minc=min(p['col'] for p in pieces);board=np.full((g,g),-1,int);ids=[]
    for p in pieces:
        r,c=p['row']-minr,p['col']-minc;i=int(p['piece_id']);ids.append(i)
        if not(0<=r<g and 0<=c<g and 0<=i<n) or board[r,c]>=0:return float('inf')
        board[r,c]=i
    if len(set(ids))!=n:return float('inf')
    return float(costs[1,board[:,:-1],board[:,1:]].sum()+costs[2,board[:-1],board[1:]].sum())

def hybrid(data,checkpoint=None,search=True,repair=True,width=32):
    started=time.perf_counter();x=data['x'];ids=data['identities'];n=len(data['kinds'])
    values=-predict(x,checkpoint) if checkpoint else baseline(x,'color')
    raw=cost_tensor(ids,values,n);relative=relative_costs(raw,1. if checkpoint else .03)
    soft=cost_tensor(ids,np.logaddexp(0,values),n) if checkpoint else raw
    candidates=[];timing={};ts=time.perf_counter()
    for tag,c in [('zolver_direct',soft),('zolver_relative',relative)]:
        r=solve(data,c);r['variant']=tag;candidates.append(r)
    timing['zolver_seconds']=time.perf_counter()-ts
    if search:
        ts=time.perf_counter()
        for fixed in [True,False]:
            r=beam_solve(data['kinds'],relative,width=width,branch=8,seconds=8,fixed_order=fixed);r['variant']='beam_fixed' if fixed else 'beam_confidence';candidates.append(r)
        # Independent traditional visual candidate; final selection uses the same learned energy.
        if checkpoint:
            color=relative_costs(cost_tensor(ids,baseline(x,'color'),n),.03)
            r=solve(data,color);r['variant']='color_zolver';candidates.append(r)
        timing['search_seconds']=time.perf_counter()-ts
    legal=[r for r in candidates if r['status']=='ok' and np.isfinite(board_energy(r['pieces'],raw))]
    if legal:
        chosen=min(legal,key=lambda r:board_energy(r['pieces'],raw));result=dict(chosen)
        if repair:
            fixed=improve(result['pieces'],raw,data['kinds'],max_passes=8);result['pieces']=fixed['pieces'];result['repair']=dict(swaps=fixed['swaps'],seconds=fixed['seconds'])
        result['energy']=board_energy(result['pieces'],raw)
    else:
        # No target information is consulted; prefer the complete Zolver output if no legal candidate exists.
        result=dict(max(candidates,key=lambda r:(r['status']=='ok',len(r['pieces']))))
    result['attempts']=[dict(variant=r['variant'],status=r['status'],seconds=r['solve_seconds'],legal=bool(np.isfinite(board_energy(r['pieces'],raw)))) for r in candidates]
    result['timing']=timing;result['solve_seconds']=time.perf_counter()-started
    return result

