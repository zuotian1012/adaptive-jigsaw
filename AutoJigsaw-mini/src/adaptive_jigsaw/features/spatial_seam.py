"""Preserve spatial seam discrepancy instead of pooling the whole edge."""
import numpy as np

def spatial_features(data):
 ids=data['identities'];a,sa,b,sb=ids.T;s=data['strips'];features=[]
 for start in range(0,len(ids),2048):
  sl=slice(start,start+2048);left=s[a[sl],sa[sl],:,3:-3,:];right=s[b[sl],sb[sl],:,::-1,:][:,:,3:-3,:];diff=np.abs(left-right)
  parts=[diff[:,:,sector,:].mean(2).reshape(len(left),-1) for sector in np.array_split(np.arange(diff.shape[2]),4)]
  features.append(np.concatenate(parts,axis=1))
 raw=np.concatenate([data['x'],np.concatenate(features)],axis=1).astype(np.float32)
 return np.concatenate([raw,np.log1p(raw/.001)],axis=1).astype(np.float32)
