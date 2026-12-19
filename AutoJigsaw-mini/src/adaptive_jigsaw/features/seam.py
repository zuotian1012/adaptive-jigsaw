"""Fast input-only boundary descriptors and vectorized seam compatibility."""
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image
from adaptive_jigsaw.features.jigshape_roi import _baselines

VERSION='seam-rgb-gradient-v1'

def extract(path,grid,samples=64):
    started=time.perf_counter()
    image=np.asarray(Image.open(path).convert('RGB'));h,w=image.shape[:2]
    # JigShape display has one number line below each piece and an outer margin.
    # Infer cell centers from component geometry, never target metadata.
    delta=np.max(np.abs(image.astype(np.int16)-image[0,0].astype(np.int16)),axis=2)
    contours,_=cv2.findContours((delta>3).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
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

def candidate_features(data):
    s=data['strips'];k=data['kinds'];n=len(s);features=[];identities=[]
    for side in [1,2]:
        opposite=(side+2)%4
        ii,jj=np.where((k[:,side,None]+k[None,:,opposite]==1)&(np.arange(n)[:,None]!=np.arange(n)[None,:]))
        a=s[ii,side];b=s[jj,opposite,:,::-1,:]
        # Exclude the corner pixels, shared by two edges and unstable under extraction.
        a=a[:,:,3:-3,:];b=b[:,:,3:-3,:]
        chunks=[]
        for depth in range(4):
            diff=np.abs(a[:,depth]-b[:,depth]);chunks.extend([diff.mean(1),np.sqrt((diff**2).mean(1)),np.quantile(diff,.75,axis=1)])
        # Extrapolate each side to the seam and compare the normal derivatives.
        ga=a[:,1]-a[:,0];gb=b[:,1]-b[:,0]
        residual=(a[:,0]-ga)-(b[:,0]-gb)
        chunks.extend([np.abs(residual).mean(1),np.abs(ga+gb).mean(1),
                       np.abs(np.diff(a[:,0],axis=1)-np.diff(b[:,0],axis=1)).mean(1),
                       a[:,0].std(1)+b[:,0].std(1)])
        x=np.concatenate(chunks,axis=1).astype('float32')
        features.append(x);identities.append(np.stack([ii,np.full(len(ii),side),jj,np.full(len(ii),opposite)],1))
    return np.concatenate(features),np.concatenate(identities)

def labels(identities,truth):
    delta=[(-1,0),(0,1),(1,0),(0,-1)]
    return np.array([tuple(np.subtract(truth[str(int(b))],truth[str(int(a))]))==delta[int(sa)] for a,sa,b,sb in identities],dtype=np.int64)

def cost_tensor(identities,values,n):
    costs=np.full((4,n,n),np.inf,dtype=np.float64)
    for (a,sa,b,sb),v in zip(identities,values):costs[sa,a,b]=costs[sb,b,a]=v
    return costs

def refine_types(data):
    """Robust input-only polarity estimate; ignore isolated segmentation notches."""
    out={k:v.copy() if hasattr(v,'copy') else v for k,v in data.items()}
    kinds=out['kinds'].copy()
    for i,curves in enumerate(data['curves']):
        for side,xy in enumerate(curves):
            start,end=xy[0],xy[-1];v=end-start;length=np.linalg.norm(v);normal=np.array([-v[1],v[0]])/length
            outward=-(xy-start)@normal
            high=float(np.quantile(outward,.8));low=float(-np.quantile(outward,.2))
            threshold=max(2.,length*.035)
            kinds[i,side]=2 if max(high,low)<threshold else int(high>low)
    out['kinds']=kinds
    return out
