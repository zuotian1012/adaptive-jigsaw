"""Additional interior samples with per-piece polygon validity masks."""
import numpy as np
import cv2
from PIL import Image
DEPTHS=np.array([12.,20.,32.])
def interior(path,data):
 image=np.asarray(Image.open(path).convert('RGB'));xy=data['curves'];canvas=np.zeros(image.shape[:2],np.uint16)
 for i,curves in enumerate(xy):cv2.fillPoly(canvas,[np.rint(curves.reshape(-1,2)).astype(np.int32)],i+1)
 tangent=np.gradient(xy,axis=2);tangent/=np.maximum(np.linalg.norm(tangent,axis=3,keepdims=True),1e-6);normal=np.stack([-tangent[:,:,:,1],tangent[:,:,:,0]],axis=3);maps=xy[:,:,None]+DEPTHS[None,None,:,None,None]*normal[:,:,None];mx=maps[...,0].reshape(-1,64).astype(np.float32);my=maps[...,1].reshape(-1,64).astype(np.float32)
 colors=cv2.remap(image,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(len(xy),4,3,64,3).astype(np.float32)/255
 ids=cv2.remap(canvas,mx,my,cv2.INTER_NEAREST).reshape(len(xy),4,3,64);valid=ids==(np.arange(len(xy))+1)[:,None,None,None]
 return colors,valid

def additional(data,colors,valid):
 a,sa,b,sb=data['identities'].T;rows=[]
 for start in range(0,len(a),2048):
  q=slice(start,start+2048);left=colors[a[q],sa[q],:,3:-3];right=colors[b[q],sb[q],:,::-1][:,:,3:-3];mask=valid[a[q],sa[q],:,3:-3]&valid[b[q],sb[q],:,::-1][:,:,3:-3];den=np.maximum(mask.sum(2),1)[:,:,None];weights=mask[:,:,:,None];diff=left-right;mean=(abs(diff)*weights).sum(2)/den;rms=np.sqrt((diff**2*weights).sum(2)/den);lm=(left*weights).sum(2)/den;rm=(right*weights).sum(2)/den;std=np.sqrt(((left-lm[:,:,None])**2*weights).sum(2)/den)+np.sqrt(((right-rm[:,:,None])**2*weights).sum(2)/den);rows.append(np.concatenate([mean.reshape(len(left),-1),rms.reshape(len(left),-1),std.reshape(len(left),-1),mask.mean(2)],axis=1))
 return np.concatenate(rows).astype(np.float32)

def transform(data,extra):
 raw=np.concatenate([data['x'],extra],axis=1);return np.concatenate([raw,np.log1p(raw/.001)],axis=1).astype(np.float32)
