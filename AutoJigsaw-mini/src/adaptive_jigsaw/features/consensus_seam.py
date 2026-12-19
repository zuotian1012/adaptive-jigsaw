"""Fast input-only boundary descriptors and vectorized seam compatibility."""
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image
from adaptive_jigsaw.features.jigshape_roi import _baselines

VERSION='seam-consensus-core-v1'

def extract(path,grid,samples=64):
    started=time.perf_counter()
    image=np.asarray(Image.open(path).convert('RGB'));h,w=image.shape[:2]
    # JigShape display has one number line below each piece and an outer margin.
    # Infer cell centers from component geometry, never target metadata.
    delta=np.max(np.abs(image.astype(np.int16)-image[0,0].astype(np.int16)),axis=2)
    contours,_=cv2.findContours((delta>0).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    bins={}
    for c in contours:
        area=cv2.contourArea(c)
        if area<80:continue
        x,y,cw,ch=cv2.boundingRect(c)
        row=min(grid-1,int((y+ch/2)/h*grid));col=min(grid-1,int((x+cw/2)/w*grid))
        ident=row*grid+col
        if ident not in bins or area>bins[ident][0]:bins[ident]=(area,c[:,0,:])
    if len(bins)!=grid*grid:raise ValueError(f'Input cell extraction: {len(bins)} of {grid*grid}')
    # The renderer uses a common square core and display-cell spacing.
    boxes=[]
    for ident in range(grid*grid):
        contour=bins[ident][1];left,right=_baselines(contour,0);top,bottom=_baselines(contour,1);boxes.append([left,top,right,bottom])
    boxes=np.asarray(boxes);predicted=np.empty_like(boxes)
    for dim in range(4):
        indices=np.arange(grid*grid)%grid if dim%2==0 else np.arange(grid*grid)//grid
        levels=np.array([np.median(boxes[indices==j,dim]) for j in range(grid)])
        spacing=np.median(np.diff(levels));offset=np.median(boxes[:,dim]-spacing*indices)
        predicted[:,dim]=np.rint(offset+spacing*indices).astype(int)
    strips=[];kinds=[];curves=[];lengths=[]
    for ident in range(grid*grid):
        contour=bins[ident][1]
        left,right=_baselines(contour,0);top,bottom=_baselines(contour,1)
        proposed=predicted[ident]
        if np.max(np.abs(np.array([left,top,right,bottom])-proposed))>3:left,top,right,bottom=map(int,proposed)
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
