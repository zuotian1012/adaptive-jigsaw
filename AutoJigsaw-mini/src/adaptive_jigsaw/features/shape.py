"""Continuous, contact-consistent contour costs; no position labels are used."""
import numpy as np


def canonical_curve(points, samples=64):
    """Arc-length samples in an edge's chord frame, normalized by chord length."""
    points=np.asarray(points,dtype=np.float64)
    chord=points[-1]-points[0];length=float(np.linalg.norm(chord))
    if length<1:raise ValueError('Degenerate edge chord')
    tangent=chord/length;normal=np.array([-tangent[1],tangent[0]])
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    keep=np.r_[True,np.diff(arc)>1e-10];arc=arc[keep];points=points[keep]
    at=np.linspace(0.,arc[-1],samples)
    sampled=np.column_stack([np.interp(at,arc,points[:,i]) for i in range(2)])-points[0]
    return np.column_stack((sampled@tangent,sampled@normal))/length,length


def continuous_costs(a,b,length_a,length_b):
    """Opposite contour orientations are reversed and normals complemented."""
    from scipy.spatial.distance import cdist
    contact=np.column_stack((1.-b[::-1,0],-b[::-1,1]))
    rms=float(np.sqrt(np.square(a-contact).sum(axis=1).mean()))
    distances=cdist(a,contact)
    chamfer=float((distances.min(axis=0).mean()+distances.min(axis=1).mean())/2)
    relative_length=abs(length_a-length_b)/max((length_a+length_b)/2,1.)
    return rms,chamfer,relative_length
