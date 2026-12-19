"""Grid border-count calibration for axis-aligned complete square puzzles."""
import numpy as np
from adaptive_jigsaw.features.reliable_seam import extract as original_extract

def calibrate(data):
 out=dict(data);kinds=data['kinds'].copy();n=len(kinds);g=int(n**.5);changed=[]
 for side in range(4):
  if (kinds[:,side]==2).sum()==g:continue
  flat=[];polarity=[]
  for xy in data['curves'][:,side]:
   v=xy[-1]-xy[0];length=np.linalg.norm(v);normal=np.array([-v[1],v[0]])/max(length,1e-6);dev=-(xy-xy[0])@normal
   high=np.quantile(dev,.8);low=-np.quantile(dev,.2);flat.append(max(high,low)/max(length,1e-6));polarity.append(int(high>low))
  selected=np.argsort(flat,kind='stable')[:g];new=np.array(polarity,dtype=np.int8);new[selected]=2
  changed.extend([[int(i),side] for i in np.flatnonzero(new!=kinds[:,side])]);kinds[:,side]=new
 out['kinds']=kinds;out['border_changes']=np.array(changed,dtype=int).reshape(-1,2)
 out.pop('x',None);out.pop('identities',None)
 return out

def extract(path,grid,samples=64):
 return calibrate(original_extract(path,grid,samples))
