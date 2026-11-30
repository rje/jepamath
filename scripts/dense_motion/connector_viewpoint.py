"""Camera-registered comparisons for physically identical layouts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.three_cap_assembly import build,load,Reject
from dense_motion.touching_pieces import extract

VIEWS=('reference','azimuth','tilt')
SETTINGS=((0,1),(1,0))


@torch.inference_mode()
def pack(root,c):
    nets=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    banks=[{} for _ in VIEWS];ids=[];bad=Counter();poses=[]
    for rank in range(16):
        for at in range(2000):
            ident=427000000+c*200000+rank*1000+(at//1000)*70000+at%1000
            try:
                batch={(i,q,t,m):build(ident,c,rank,scale=scale,matched=True,touching=bool(t),outward=True,
                                        common_motion=bool(m),view=view) for i,view in enumerate(VIEWS)
                       for q,scale in enumerate((.85,1.15)) for t,m in SETTINGS}
                break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((c,rank,bad))
        ids.append(ident)
        pose=np.array([[batch[i,0,0,1][key] for key in ('camera_pos','camera_target')] for i in range(3)])
        delta=pose[:,0]-pose[:,1];dist=np.linalg.norm(delta,axis=1)
        tilt=np.degrees(np.arccos(delta[:,2]/dist));az=np.degrees(np.arctan2(delta[:,1],delta[:,0]))
        np.testing.assert_allclose(dist,dist[0]);np.testing.assert_allclose(pose[:,1],np.broadcast_to(pose[0,1],(3,3)))
        np.testing.assert_allclose([az[1]-az[0],az[2]-az[0],tilt[1]-tilt[0],tilt[2]],[55,0,0,32],atol=1.e-9)
        poses.append(pose)
        for (i,q,t,m),z in batch.items():
            ref=batch[0,q,t,m]
            np.testing.assert_array_equal(z['material'],ref['material'])
            if t:
                np.testing.assert_array_equal(z['movies'][:,0],np.broadcast_to(z['movies'][0,0],z['movies'][:,0].shape))
            if i:assert not np.array_equal(z['movies'],ref['movies'])
            folder=root/VIEWS[i];folder.mkdir(exist_ok=True)
            if rank==0:np.savez_compressed(folder/f'example-{c}-{q}-{t}-{m}.npz',movies=z['movies'],empty=z['empty'])
            extract(banks[i],z,rank,q,t,m,nets)
    for v,bank in zip(VIEWS,banks,strict=True):np.savez_compressed(root/v/f'cell-{c}.npz',ids=ids,**bank)
    np.savez_compressed(root/f'pose-{c}.npz',ids=ids,poses=poses)
    (root/f'render-{c}.json').write_text(json.dumps(dict(rejected=bad))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('c',type=int)
    a=p.parse_args();pack(a.root,a.c)
