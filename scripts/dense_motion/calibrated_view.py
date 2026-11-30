"""Rectify object trajectories and the patch sampling grid using real tray-floor marker images."""
import argparse
from collections import Counter
from pathlib import Path
import json
import cv2
import numpy as np
import torch
from dense_motion.three_cap_assembly import camera_view,build,record,load,Reject
from dense_motion.two_groups import scene,render_rows
from dense_motion.crowded_binding_data import candidates,pair_features
from dense_motion.two_groups_score import tracks
from dense_motion.appearance_lesson_data import patches
from dense_motion.connector_viewpoint import SETTINGS

CHECK=np.array([1,5,6,10])


def transform(points,H):
    pts=np.asarray(points)
    flat=pts.reshape(-1,2)
    # Coordinates and both matrices are in row,column order throughout.
    result=np.c_[flat,np.ones(len(flat))]@H.T
    return (result[:,:2]/result[:,2:]).reshape(pts.shape)


def calibration(b):
    rows=[[]]
    for y in (-.045,0,.045):
        for x in (-.054,-.018,.018,.054):
            rows.append([(np.array([x,y]),np.array([.006,.006]),(.98,.03,.8,1.),0.)])
    loc=[]
    for view in ('reference','tilt'):
        frames=render_rows(camera_view(b,view),rows,half_height=.0005)
        delta=abs(frames[1:].astype(int)-frames[0]).max(-1)>10
        if delta.sum((1,2)).min()<4:raise Reject('calibration fiducial visibility')
        loc.append(np.stack([np.argwhere(region).mean(0) for region in delta]))
    ref,tilt=loc
    train=np.ones(12,bool);train[CHECK]=False
    H,_=cv2.findHomography(tilt[train],ref[train],method=0)
    if H is None or not np.isfinite(H).all():raise Reject('invalid tray homography')
    difference=transform(tilt[CHECK],H)-ref[CHECK]
    rms=np.sqrt(np.sum(difference**2,axis=1).mean())
    if rms>1:raise Reject('held fiducial alignment')
    return H,rms,np.array(loc)


@torch.inference_mode()
def pack(root,c):
    nets=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    ids=[];errs=[];landmarks=[];bad=Counter()
    banks=[{k:[] for k in ('x','rect_x','patch','rect_patch','rows','edges','targets')} for s in (0,1)]
    for rank in range(16):
        for at in range(2000):
            ident=428000000+c*200000+rank*1000+(at//1000)*70000+at%1000
            try:
                H,rms,loc=calibration(scene(ident,c))
                views={(i,q,t,m):build(ident,c,rank,scale=scale,matched=True,touching=bool(t),outward=True,
                                    common_motion=bool(m),view=view) for i,view in enumerate(('reference','tilt'))
                       for q,scale in enumerate((.85,1.15)) for t,m in SETTINGS}
                break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((c,rank,bad))
        ids.append(ident);errs.append(rms);landmarks.append(loc)
        for (i,q,t,m),z in views.items():
            native={};record(native,z,rank,nets);inverse=np.linalg.inv(H)
            for s,bank in enumerate(banks):
                path=native[f'{s}_{rank}'];ev=native[f'gone_{s}_{rank}']
                for w,clip in enumerate(path):
                    n,pairs,x=candidates(clip,16);pts,valid=tracks(clip)
                    original=patches(pts[0],pairs,z['movies'][w,0],z['empty'])
                    if i:
                        rect=transform(pts,H);rx=pair_features(rect,valid,pairs)
                        rp=patches(rect[0],pairs,z['movies'][w,0],z['empty'],lambda a:transform(a,inverse))
                    else:
                        # Run the identity through the same code path and verify the observations.
                        rect=transform(pts,np.eye(3));rx=pair_features(rect,valid,pairs)
                        rp=patches(rect[0],pairs,z['movies'][w,0],z['empty'],lambda a:transform(a,np.eye(3)))
                        np.testing.assert_array_equal(rx,x);np.testing.assert_array_equal(rp,original)
                    bank['rows'].append([i,q,t,m,w,n,len(pairs)]);bank['edges'].extend(pairs)
                    for a,b in pairs:
                        e=ev[w];bank['targets'].append(e[a].sum()==e[b].sum()==1 and e[a].argmax()==e[b].argmax())
                    for key,items in [('x',x),('rect_x',rx),('patch',original),('rect_patch',rp)]:bank[key].extend(items)
            if rank==0:np.savez_compressed(root/f'example-{c}-{i}-{q}-{t}-{m}.npz',movies=z['movies'],empty=z['empty'],matrix=H,markers=loc)
    for s,b in enumerate(banks):np.savez_compressed(root/f'cell-{c}-{s}.npz',ids=ids,**b)
    np.savez_compressed(root/f'calibration-{c}.npz',ids=ids,rms=errs,centers=landmarks)
    (root/f'render-{c}.json').write_text(json.dumps(dict(rejected=bad))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('c',type=int)
    a=p.parse_args();pack(a.root,a.c)
