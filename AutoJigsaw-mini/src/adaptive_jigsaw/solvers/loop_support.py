"""Experimental four-edge cycle support, computed exclusively from input costs."""
import numpy as np

def loop_costs(costs,weight=.5):
 n=costs.shape[1];out=costs.copy()
 for side in [1,2]:
  supports=[]
  for perpendicular in [(side+1)%4,(side+3)%4]:
   a=costs[perpendicular];b=costs[side];via=np.full((n,n),np.inf)
   for k in range(n):via=np.minimum(via,a[:,k,None]+b[k,None,:])
   cycle=np.full((n,n),np.inf)
   for k in range(n):cycle=np.minimum(cycle,via[:,k,None]+a[None,:,k])
   supports.append(cycle)
  support=np.minimum(*supports);finite=np.isfinite(costs[side])&np.isfinite(support);out[side,finite]+=weight*support[finite];out[(side+2)%4]=out[side].T
 return out
