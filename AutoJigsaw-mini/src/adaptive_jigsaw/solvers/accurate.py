"""Confidence-anchored region reconstruction on top of the Zolver candidates."""
import time
import numpy as np
from adaptive_jigsaw.features.seam import cost_tensor
from adaptive_jigsaw.neural_experiment import predict,baseline
from adaptive_jigsaw.solvers.neural_search import enhanced,canonical
from adaptive_jigsaw.solvers.neural_zolver import board_energy
from adaptive_jigsaw.solvers.component_search import assemble
from adaptive_jigsaw.solvers.region_search import region_solve
from adaptive_jigsaw.solvers.local_repair import improve
from adaptive_jigsaw.solvers.confidence import relative_costs


def model_input(data,checkpoint):
    if checkpoint is not None and len(checkpoint['mean'])==96 and data['x'].shape[1]==48:
        data=dict(data);data['x']=np.concatenate([data['x'],np.log1p(data['x']/.001)],axis=1).astype(np.float32)
    return data


def accurate(data,checkpoint=None,max_regions=24):
    started=time.perf_counter();data=model_input(data,checkpoint);n=len(data['kinds']);g=int(n**.5)
    values=-predict(data['x'],checkpoint) if checkpoint else baseline(data['x'],'color')
    raw=cost_tensor(data['identities'],values,n);relative=relative_costs(raw,1. if checkpoint else .03)
    original=enhanced(data,checkpoint);original['variant']='enhanced';candidates=[original];full=assemble(data['kinds'],relative);full['variant']='component';candidates.append(full)
    agree=original['status']=='ok' and full['status']=='ok' and canonical(original['pieces'])==canonical(full['pieces'])
    attempts=0;seen=set()
    if not agree:
        for threshold in [.05,.2,.5,1.,2.]:
            parts=assemble(data['kinds'],relative,cutoff=threshold)
            if parts['status']=='ok':parts['variant']='component_threshold';candidates.append(parts);continue
            for group in sorted(parts['groups'],key=lambda v:len(v['ids']),reverse=True)[:3]:
                if len(group['ids'])<8:continue
                lr,hr,lc,hc=group['limits']
                if (hr-lr+1)*(hc-lc+1)>4:continue
                ids=np.asarray(group['ids']);coords=np.asarray(group['positions'])
                for dy in range(lr,hr+1):
                    for dx in range(lc,hc+1):
                        if attempts>=max_regions:break
                        board=np.full(n,-1);points=coords+[dy,dx];board[points[:,0]*g+points[:,1]]=ids;key=board.tobytes()
                        if key in seen:continue
                        seen.add(key);attempts+=1
                        r=region_solve(data['kinds'],relative,board,seconds=2,max_nodes=5000);r['variant']='region';r['anchor_size']=len(ids);r['threshold']=threshold;candidates.append(r)
    legal=[r for r in candidates if r['status']=='ok' and np.isfinite(board_energy(r['pieces'],raw))]
    result=dict(min(legal,key=lambda r:board_energy(r['pieces'],raw))) if legal else dict(original)
    if legal:
        fixed=improve(result['pieces'],raw,data['kinds'],max_passes=32);result['pieces']=fixed['pieces'];result['repair_swaps']=fixed['swaps'];result['energy']=board_energy(result['pieces'],raw)
    result['region_attempts']=attempts;result['component_agreement']=agree;result['solve_seconds']=time.perf_counter()-started
    result['candidate_summary']=[dict(variant=r['variant'],status=r['status'],legal=bool(np.isfinite(board_energy(r['pieces'],raw)))) for r in candidates]
    return result
