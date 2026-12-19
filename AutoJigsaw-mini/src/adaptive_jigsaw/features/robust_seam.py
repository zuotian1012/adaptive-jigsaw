"""Fast input-only boundary descriptors and vectorized seam compatibility."""
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image
from adaptive_jigsaw.features.jigshape_roi import _baselines

VERSION='seam-exact-background-v1'

def extract(path,grid,samples=64,close=False):
    started=time.perf_counter()
    image=np.asarray(Image.open(path).convert('RGB'));h,w=image.shape[:2]
    # JigShape display has one number line below each piece and an outer margin.
    # Infer cell centers from component geometry, never target metadata.
    delta=np.max(np.abs(image.astype(np.int16)-image[0,0].astype(np.int16)),axis=2)
    mask=(delta>0).astype(np.uint8)
    if close:
        for row in range(grid):
            for col in range(grid):
                y0,y1=int(row*h/grid),int((row+1)*h/grid);x0,x1=int(col*w/grid),int((col+1)*w/grid)
                tile=mask[y0:y1,x0:x1];tile[:]=cv2.morphologyEx(tile,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
                tile[0]=0;tile[-1]=0;tile[:,0]=0;tile[:,-1]=0
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    bins={}
    for c in contours:
        area=cv2.contourArea(c)
        if area<80:continue
        x,y,cw,ch=cv2.boundingRect(c)
        row=min(grid-1,int((y+ch/2)/h*grid));col=min(grid-1,int((x+cw/2)/w*grid))
        ident=row*grid+col
        if ident not in bins or area>bins[ident][0]:bins[ident]=(area,c[:,0,:])
    if len(bins)!=grid*grid:raise ValueError(f'Input cell extraction: {len(bins)} of {grid*grid}')
    strips=[];kinds=[];curves=[];lengths=[]
    for ident in range(grid*grid):
        contour=bins[ident][1]
        left,right=_baselines(contour,0);top,bottom=_baselines(contour,1)
        if min(right-left,bottom-top)<10:raise ValueError('Degenerate square core')
        corners=np.array([[left,top],[right,top],[right,bottom],[left,bottom]])
        indices=[int(np.square(contour-c).sum(1).argmin()) for c in corners]
        own=[];types=[];geo=[];ls=[]
        for side in range(4):
            a,b=indices[side],indices[(side+1)%4]
            f=contour[(np.arange((b-a)%len(contour)+1)+a)%len(contour)]
            r=contour[(a-np.arange((a-b)%len(contour)+1))%len(contour)]
            curve=(f if len(f)<len(r) else r).astype(float)
            dev=[top-curve[:,1],curve[:,0]-right,curve[:,1]-bottom,left-curve[:,0]][side]
            extreme=dev[np.abs(dev).argmax()];types.append(2 if abs(extreme)<=2 else int(extreme>0))
            arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(curve,axis=0),axis=1))]
            at=np.linspace(0,arc[-1],samples)
            xy=np.stack([np.interp(at,arc,curve[:,c]) for c in range(2)],1)
            tangent=np.gradient(xy,axis=0);tangent/=np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-6)
            normal=np.stack([-tangent[:,1],tangent[:,0]],1)
            # Clockwise N,E,S,W edge traversal makes the right normal interior.
            maps=xy[None,:,:]+np.array([1.5,3.,5.,8.])[:,None,None]*normal[None,:,:]
            colors=cv2.remap(image,maps[:,:,0].astype('float32'),maps[:,:,1].astype('float32'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            own.append(colors.astype('float32')/255);geo.append(xy);ls.append(np.linalg.norm(curve[-1]-curve[0]))
        strips.append(own);kinds.append(types);curves.append(geo);lengths.append(ls)
    return dict(strips=np.asarray(strips),kinds=np.asarray(kinds,dtype=np.int8),curves=np.asarray(curves),lengths=np.asarray(lengths),extraction_seconds=np.array(time.perf_counter()-started))
