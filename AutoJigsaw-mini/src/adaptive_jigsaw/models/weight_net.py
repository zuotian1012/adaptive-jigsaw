"""850-parameter pairwise weight gate, ranking training, portable JSON checkpoint."""
import time
import numpy as np
from adaptive_jigsaw.common import write_json
from adaptive_jigsaw.matching.adaptive import predict_weights

FEATURE_VERSION='lab-shape-v1'

def labeled_pairs(path, truth, puzzle_number=0):
    values=np.load(path)
    x,costs,identities,legacy=values['x'],values['costs'],values['identities'],values['legacy']
    delta=((-1,0),(0,1),(1,0),(0,-1))
    labels=[]
    for a,sa,b,sb in identities:
        ra,ca=truth[str(a)];rb,cb=truth[str(b)]
        labels.append(int((rb-ra,cb-ca)==delta[sa] and (sa-sb)%4==2))
    y=np.asarray(labels,dtype=np.int64)
    groups=puzzle_number*100000+identities[:,0]*4+identities[:,1]
    reverse=puzzle_number*100000+identities[:,2]*4+identities[:,3]
    out={'x':np.concatenate((x,x)), 'costs':np.concatenate((costs,costs)),
         'y':np.concatenate((y,y)), 'group':np.concatenate((groups,reverse)),
         'legacy':np.concatenate((legacy,legacy))}
    valid=np.isfinite(out['x']).all(axis=1)&np.isfinite(out['costs']).all(axis=1)&np.isfinite(out['legacy'])
    return {key:value[valid] for key,value in out.items()}

def merge_pairs(items):
    return {key:np.concatenate([item[key] for item in items]) for key in items[0]}

def ranking_metrics(data, checkpoint=None):
    costs=data['costs']
    if checkpoint is None: weights=np.full((len(costs),2),.5)
    else: weights=predict_weights(data['x'],checkpoint)
    scores={'original':data['legacy'],'fixed':costs.mean(axis=1),'adaptive':(costs*weights).sum(axis=1)}
    result={'rows':len(costs),'positive_rows':int(data['y'].sum()),'queries':0}
    correct={name:0 for name in scores}
    for group in np.unique(data['group']):
        ids=np.flatnonzero(data['group']==group)
        if not np.any(data['y'][ids]): continue
        result['queries']+=1
        for name,score in scores.items(): correct[name]+=int(data['y'][ids[np.argmin(score[ids])]])
    result.update({name+'_top1':value/max(result['queries'],1) for name,value in correct.items()})
    result['mean_color_weight']=float(weights[:,0].mean())
    return result

def train_gate(data, checkpoint_path, source_ids, steps=600, seed=42):
    import torch
    from torch import nn
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=nn.Sequential(nn.Linear(8,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,2)).to(device)
    mean=data['x'].mean(axis=0);std=np.maximum(data['x'].std(axis=0),1e-3)
    x=torch.as_tensor((data['x']-mean)/std,dtype=torch.float32,device=device)
    costs=torch.as_tensor(data['costs'],dtype=torch.float32,device=device)
    queries=[]
    for group in np.unique(data['group']):
        ids=np.flatnonzero(data['group']==group)
        pos=ids[data['y'][ids]==1];neg=ids[data['y'][ids]==0]
        if len(pos) and len(neg):
            hard=neg[np.argsort(data['costs'][neg].mean(axis=1))[:16]]
            queries.append((pos,neg,hard))
    if not queries: raise ValueError('No trainable positive/negative edge groups')
    optimizer=torch.optim.Adam(model.parameters(),lr=2e-3,weight_decay=1e-4)
    history=[];started=time.perf_counter()
    for step in range(steps):
        picked=rng.integers(len(queries),size=256)
        positive=[];negative=[]
        for q in picked:
            pos,neg,hard=queries[q]
            positive.append(rng.choice(pos));negative.append(rng.choice(hard if rng.random()<.5 else neg))
        a=torch.as_tensor(positive,device=device);b=torch.as_tensor(negative,device=device)
        wa=torch.softmax(model(x[a]),dim=-1);wb=torch.softmax(model(x[b]),dim=-1)
        sa=(wa*costs[a]).sum(-1);sb=(wb*costs[b]).sum(-1)
        loss=torch.nn.functional.softplus(8*(sa-sb)+.2).mean()
        optimizer.zero_grad();loss.backward();optimizer.step()
        if step%100==0 or step==steps-1: history.append({'step':step,'ranking_loss':float(loss.detach().cpu())})
    checkpoint={'feature_version':FEATURE_VERSION,'architecture':[8,32,16,2],
        'parameter_count':sum(p.numel() for p in model.parameters()),'seed':seed,'steps':steps,
        'source_ids':source_ids,'device':device,'gpu':torch.cuda.get_device_name(0) if device=='cuda' else None,
        'training_seconds':time.perf_counter()-started,'mean':mean.tolist(),'std':std.tolist(),
        'layers':[{'weight':m.weight.detach().cpu().tolist(),'bias':m.bias.detach().cpu().tolist()}
                  for m in model if isinstance(m,nn.Linear)],'history':history,'training_queries':len(queries)}
    checkpoint['train_metrics']=ranking_metrics(data,checkpoint)
    write_json(checkpoint_path,checkpoint)
    return checkpoint
