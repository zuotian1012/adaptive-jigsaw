import numpy as np,cv2
from PIL import Image

def patches(path,d):
    im=np.asarray(Image.open(path).convert('RGB'));patch=[];profiles=[]
    for curves in d['curves']:
        x,y,w,h=cv2.boundingRect(curves.reshape(-1,2).astype(np.int32));mask=np.zeros((h,w),np.uint8);cv2.fillPoly(mask,[(curves.reshape(-1,2)-[x,y]).astype(np.int32)],255)
        for side,xy in enumerate(curves):
            v=xy[-1]-xy[0];length=np.linalg.norm(v);t=v/length;normal=np.array([-t[1],t[0]])
            # A contiguous rectangular image region, not a bank of manually weighted depths.
            tangent=np.gradient(xy,axis=0);tangent/=np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-6)
            inward=np.stack([-tangent[:,1],tangent[:,0]],axis=1)
            maps=xy[None]+np.linspace(.5,.20*length,24)[:,None,None]*inward[None]
            rgb=cv2.remap(im,maps[...,0].astype('float32'),maps[...,1].astype('float32'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            valid=cv2.remap(mask,(maps[...,0]-x).astype('float32'),(maps[...,1]-y).astype('float32'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
            rgb[valid==0]=0;z=np.concatenate([rgb,valid[...,None]],2)
            profile=-((xy-xy[0])@normal)/length
            if side in [0,3]:z=z[:,::-1];profile=profile[::-1]
            patch.append(z.transpose(2,0,1));profiles.append(profile)
    ids=d['identities'];a=ids[:,0]*4+ids[:,1];b=ids[:,2]*4+ids[:,3];profiles=np.array(profiles)
    shape=np.abs(profiles[a]+profiles[b]).mean(1)
    # One simple photometric continuity cue, no multi-depth cost bank.
    color=d['x'][:,:3].mean(1)
    return dict(patches=np.array(patch),shape=shape.astype('float32'),color=color.astype('float32'),a=a,b=b)
