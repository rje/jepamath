"""Freeze one teaching location per RGB change and a spatially displaced control."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from dense_motion.quantity_real_donor_quality import extract


def make(path):
    expected=Path(__file__).with_name('local-real-stock.sha256').read_text().strip()
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
    with np.load(path) as data:
        scenes,boxes=data['scenes'],data['boxes']
    rng=np.random.default_rng(4419)
    points=np.zeros((*boxes.shape[:3],2,2),dtype=int)
    rectangles=np.zeros((*boxes.shape[:3],2,4),dtype=int)
    fallback=0
    for g,v,i in np.ndindex(boxes.shape[:3]):
        before,after=scenes[g,v,i:i+2]
        y0,y1,x0,x1=map(int,boxes[g,v,i])
        y,x=np.mgrid[:24,:32]*4
        allowed=(y>=y0)&(y<y1)&(x>=x0)&(x<x1)
        assert allowed.any()
        depth=distance_transform_edt(extract(before,after))[::4,::4]
        if depth[allowed].max()==0:
            depth=-((y-(y0+y1-1)/2)**2+(x-(x0+x1-1)/2)**2)
            fallback+=1
        py,px=np.unravel_index(np.where(allowed,depth,-np.inf).argmax(),allowed.shape)
        # Move the whole rectangle by a grid-aligned shift. The target retains its offset.
        sy,sx=np.mgrid[-(y0//4):(96-y1)//4+1,-(x0//4):(128-x1)//4+1]
        valid=(abs(sy*4)>=y1-y0)|(abs(sx*4)>=x1-x0)
        if not valid.any():
            distance=sy**2+sx**2
            valid=distance==distance.max()
        options=np.argwhere(valid)
        idx=tuple(options[rng.integers(len(options))])
        dy,dx=int(sy[idx]),int(sx[idx])
        points[g,v,i]=[[py,px],[py+dy,px+dx]]
        rectangles[g,v,i]=[[y0,y1,x0,x1],[y0+4*dy,y1+4*dy,x0+4*dx,x1+4*dx]]
    return dict(rgb_sha256=expected,order=['aligned','displaced'],fallback=fallback,
                points=points.tolist(),rectangles=rectangles.tolist())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('package',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    data=make(a.package);a.out.write_text(json.dumps(data,separators=(',',':'))+'\n')
    print('380 teaching pairs; center fallbacks',data['fallback'])
