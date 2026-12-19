"""Candidate-set reliability statistics; no identities or targets are features."""
import numpy as np

def context_features(costs, pair_features):
    values=[]
    for column in range(2):
        scores=np.sort(costs[:,column])
        values.extend([scores[0],scores.mean(),scores.std(),scores[1]-scores[0] if len(scores)>1 else 0.])
    centered=costs.astype(np.float64)-costs.astype(np.float64).mean(axis=0)
    denominator=float(np.linalg.norm(centered[:,0])*np.linalg.norm(centered[:,1]))
    corr=float(centered[:,0]@centered[:,1]/denominator) if denominator>1e-12 else 0.
    values.extend([float(costs[:,0].argmin()==costs[:,1].argmin()),corr,
                   min(len(costs)/64.,4.),float(pair_features[:,3].mean())])
    return np.asarray(values,dtype=np.float32)

def query_rows(data):
    result=np.empty((len(data['x']),12),np.float32)
    for group in np.unique(data['group']):
        mask=data['group']==group
        result[mask]=context_features(data['costs'][mask],data['x'][mask])
    return result
