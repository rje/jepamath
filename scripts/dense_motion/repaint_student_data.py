"""Prepare RGB and matched detector-generated center targets from paired repaint films."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from dense_motion.initial_scale_confirmation import multiscale
from dense_motion.localized_probes import read
from dense_motion.motion_evidence_held import locations,window
from dense_motion.native_motion_forecast import setup
from dense_motion.native_strong_separation import paired_rows
from dense_motion.repaint_center_data import center
from dense_motion.sideways_contact_transfer import render,coatings,settings

LOCK='repaint-motion-student-lock.json'
TIMES=(0,2,3,4,1,2,3,4)


@torch.inference_mode()
def sample(root,panel,c,k):
    home=root.parent;ident=panel*1000000+c*200000+k*1000
    if paired_rows(home,panel,ident) is None:return None
    f=home/f'native-strong-rotation-{panel}'/f'{ident}.pkl.gz'
    scales=read(f)['scale_choices']
    n=3+(k//4+c)%2
    paints=settings(101+c,k,n,False)
    coats=coatings(ident,c,k,False)
    rgb=np.empty((2,8,128,128,3),np.uint8)
    scenes=np.empty((2,2,8,128,128,3),np.uint8)
    starts={};empty=None;offset=0;keep=None
    for a,strength in enumerate((.48,.96)):
        films={(q,t):render(ident,c,k,n,paints,coat,sign=t,early_rotation=True,strength=strength)
               for q,coat in enumerate(coats) for t in (0,1)}
        for q,t in np.ndindex(2,2):
            film=films[q,t]
            digest=hashlib.sha256(film['movies'][0,0].tobytes()).hexdigest()
            assert digest==starts.setdefault(q,digest)
            if empty is None:empty=film['empty'];keep=window(film)
            else:np.testing.assert_array_equal(empty,film['empty'])
        for j in range(a*4,a*4+4):
            time=TIMES[j]
            t=(j+c+k)%2
            w=(3*(j%4)+rank_shift(c,k)+a) % len(films[0,t]['movies'])
            for turn in (t,1-t):
                masks=[films[q,turn]['track_masks'][w,time] for q in (0,1)]
                ref=[np.array([center(m) for m in group]) for group in masks]
                offset=max(offset,int(abs(ref[0]-ref[1]).max()))
            for q in (0,1):
                for shift,turn in enumerate((t,1-t)):
                    scenes[q,shift,j]=films[q,turn]['movies'][w,time]
                rgb[q,j]=scenes[q,0,j]
    if offset>1:return None
    teachers,_=setup(home)
    points={}
    for s,(net,cut,_) in enumerate(teachers):
        frames={}
        for q,shift in ((0,0),(0,1),(1,0)):
            inputs=torch.from_numpy(scenes[q,shift])
            heat=multiscale(net,inputs) if scales[s,q][0] else net(inputs)[:,0].sigmoid().numpy()
            frames[q,shift]=[locations(hm,keep,'centroid',cut).astype(np.float32) for hm in heat]
        for q,j,a in np.ndindex(2,8,3):
            teacher=(0,0) if q==0 or a==0 else ((1,0) if a==1 else (0,1))
            points[s,q,j,a]=frames[teacher][j]
    return ident,rgb,empty,points,offset


def rank_shift(c,k):
    return 2*k+c+k//3


def prepare(root):
    assert json.loads((root.parent/'native-repaint-teacher/training.json').read_text())['qualifies']
    counts={};layouts=[]
    with ProcessPoolExecutor(12) as pool:
        for panel in (509,511):
            jobs=[pool.submit(sample,root,panel,c,k) for c in range(4) for k in range(24)]
            rows=[j.result() for j in jobs]
            verified=[r for r in rows if r is not None]
            layouts.extend(verified);counts[panel]=len(verified)
    assert len(set(v[0] for v in layouts))==len(layouts)
    out=root/'upload';out.mkdir(exist_ok=True)
    rgb=np.stack([v[1] for v in layouts]);empty=np.stack([v[2] for v in layouts])
    largest=max(len(pts) for v in layouts for pts in v[3].values())
    points=np.full((2,len(layouts),2,8,3,largest,2),-1,np.float32)
    for i,(_,_,_,values,_) in enumerate(layouts):
        for (s,q,j,a),pts in values.items():points[s,i,q,j,a,:len(pts)]=pts
    np.testing.assert_array_equal(points[:,:,0,:,0],points[:,:,0,:,1])
    np.testing.assert_array_equal(points[:,:,0,:,0],points[:,:,0,:,2])
    assert (points[:,:,1,:,0]!=points[:,:,1,:,1]).any() and (points[:,:,1,:,0]!=points[:,:,1,:,2]).any()
    np.savez_compressed(out/'observations.npz',rgb=rgb,empty=empty,points=points)
    for s in (0,1):
        shutil.copyfile(root.parent/'repaint-centers/results'/f'{s}-varied-2000.pt',out/f'start-{s}.pt')
    inputs=['observations.npz','start-0.pt','start-1.pt']
    lock={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in inputs}
    ok=min(counts.values())>=90
    (root/'quality.json').write_text(json.dumps(dict(qualifies=ok,layouts=counts,views_per_layout=8,
        max_targets=largest,maximum_coordinate_offset=max(v[4] for v in layouts)),indent=2)+'\n')
    if ok:Path(__file__).with_name(LOCK).write_text(json.dumps(lock,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    a=p.parse_args();prepare(a.root)
