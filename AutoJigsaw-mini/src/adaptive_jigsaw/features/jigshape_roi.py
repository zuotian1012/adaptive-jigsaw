"""Optional axis-aligned JigShape frontend, using input masks and no targets."""
from __future__ import annotations
import importlib
import numpy as np

def _baselines(points,axis):
    values=points[:,axis]
    hist=np.bincount(values-values.min())
    first=int(hist.argmax()); keep=hist.copy()
    keep[max(0,first-int(.45*len(hist))):first+int(.45*len(hist))+1]=0
    second=int(keep.argmax())
    return tuple(sorted((first+int(values.min()),second+int(values.min()))))

def extract_roi(image,labels,mapping,samples=64):
    import cv2
    Edge=importlib.import_module('Puzzle.Edge').Edge
    Piece=importlib.import_module('Puzzle.PuzzlePiece').PuzzlePiece
    enums=importlib.import_module('Puzzle.Enums')
    rgb2hsl=importlib.import_module('Puzzle.Distance').rgb2hsl
    offsets=np.asarray([(dy,dx) for dy in range(-5,6) for dx in range(-5,6) if dx*dx+dy*dy<=25])
    pieces=[]
    for record in mapping['pieces']:
        ident=int(record['piece_id']);x,y,w,h=record['prepared_bbox']
        mask=(labels[y:y+h,x:x+w]==ident+1).astype(np.uint8)
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        contour=max(contours,key=cv2.contourArea)[:,0,:]
        left,right=_baselines(contour,0);top,bottom=_baselines(contour,1)
        if min(right-left,bottom-top)<10 or abs((right-left)-(bottom-top))>max(w,h)*.15:
            raise ValueError(f'Cannot infer square core from input mask of piece {ident}')
        corners=np.asarray([[left,top],[right,top],[right,bottom],[left,bottom]])
        indices=[int(np.square(contour-c).sum(1).argmin()) for c in corners]
        boundary=np.zeros_like(mask);cv2.drawContours(boundary,[contour[:,None,:]],-1,1,1)
        interior=(mask>0)&(boundary==0)
        patch=image[y:y+h,x:x+w];edges=[]
        for side in range(4):
            a,b=indices[side],indices[(side+1)%4]
            forward=contour[(np.arange((b-a)%len(contour)+1)+a)%len(contour)]
            backward=contour[(a-np.arange((a-b)%len(contour)+1))%len(contour)]
            curve=forward if len(forward)<len(backward) else backward
            shape=curve+np.asarray([x,y])
            if side==0:deviation=top-curve[:,1]
            elif side==1:deviation=curve[:,0]-right
            elif side==2:deviation=curve[:,1]-bottom
            else:deviation=left-curve[:,0]
            extreme=deviation[np.abs(deviation).argmax()]
            kind=enums.TypeEdge.BORDER if abs(extreme)<=2 else (enums.TypeEdge.HEAD if extreme>0 else enums.TypeEdge.HOLE)
            color=[]
            for point in curve[np.linspace(0,len(curve)-1,samples).astype(int)]:
                positions=offsets+point[::-1]
                rr=np.clip(positions[:,0],0,h-1);cc=np.clip(positions[:,1],0,w-1)
                selected=interior[rr,cc]
                rgb=np.median(patch[rr[selected],cc[selected]],axis=0) if selected.any() else patch[point[1],point[0]]
                color.append(rgb2hsl(*rgb))
            edges.append(Edge(shape.copy(),np.asarray(color),kind,kind==enums.TypeEdge.BORDER,enums.directions[side]))
        pixels={(int(p[1]+y),int(p[0]+x)):None for p in contour}
        piece=Piece(edges,pixels);piece.source_id=str(ident);pieces.append(piece)
    return pieces
