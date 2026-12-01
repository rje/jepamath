"""Trace known final queries backwards and verify physical source location and appearance."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def step(later,earlier,point):
    if point is None:return None
    result,valid,_=cv2.calcOpticalFlowPyrLK(later,earlier,np.array([[point]],dtype=np.float32),None)
    if result is None or not valid[0,0]:return None
    x,y=map(float,result[0,0]);h,w=earlier.shape
    if not (0<=x<w and 0<=y<h):return None
    return (x,y)


def mismatch(a,b,p,q):
    if p is None or q is None:return None
    def crop(im,pt):return cv2.getRectSubPix(im,(11,11),pt).astype(np.float32)
    return float(np.abs(crop(a,p)-crop(b,q)).mean())


def trace(base,rows):
    output=[]
    for r in rows:
        camera=base/r['recording']/r['camera']
        times=range(r['start'],r['end']+1)
        colors=[cv2.imread(str(camera/f'color_{t:06}.jpg')) for t in times]
        greys=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in colors]
        with np.load(camera/f"label_{r['start']:06}.npz") as lab:mask=lab['seg_mask']==r['obj']
        edited=colors[0].copy();edited[mask]=colors[-1][mask]
        m=cv2.cvtColor(edited,cv2.COLOR_BGR2GRAY)
        h,w=mask.shape;y,x=r['point'];dest=((x+.5)*w/128-.5,(y+.5)*h/96-.5)
        p=dest
        for t in range(len(times)-1,1,-1):p=step(greys[t],greys[t-1],p)
        methods={}
        for k,previous,image,grey,old,alt in [
                ('dense',p,colors[1],greys[1],None,None),
                ('endpoints',dest,colors[-1],greys[-1],None,None),
                ('fixed',dest,colors[-1],greys[-1],dest,dest)]:
            if k!='fixed':old=step(grey,greys[0],previous);alt=step(grey,m,previous)
            hit=False
            if old:
                ox,oy=map(round,old);hit=bool(0<=ox<w and 0<=oy<h and mask[oy,ox])
            actual=mismatch(image,colors[0],previous,old);counter=mismatch(image,edited,previous,alt)
            correct=actual is not None and (counter is None or actual<counter)
            methods[k]=dict(location=hit,ranked=correct,actual_error=actual,edit_error=counter,point=old)
        output.append(dict(recording=r['recording'],start=r['start'],obj=r['obj'],methods=methods))
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('base','targets','out'):p.add_argument(key,type=Path)
    a=p.parse_args();cv2.setNumThreads(1)
    out=trace(a.base,json.loads(a.targets.read_text()))
    a.out.write_text(json.dumps(out,indent=2)+'\n')
    for k in ('dense','endpoints','fixed'):
        for group in ['all',*sorted(set(r['recording'] for r in out))]:
            s=[r['methods'][k] for r in out if group=='all' or r['recording']==group]
            print(k,group,len(s),sum(m['location'] for m in s),sum(m['ranked'] for m in s))
