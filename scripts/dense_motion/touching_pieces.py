"""Separate kinematic and appearance evidence in matched contacting and joined bars."""
import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np
import torch
from dense_motion.three_cap_assembly import build,load,record,Reject
from dense_motion.appearance_lesson_data import patches
from dense_motion.common_motion import gap_features
from dense_motion.crowded_binding_data import candidates


def extract(out,z,rank,q,t,m,nets):
    bank={};record(bank,z,rank,nets)
    for s in (0,1):
        k=f'{rank}_{q}_{t}_{m}_{s}';pts=bank[f'{s}_{rank}']
        out[k]=pts;out['gone_'+k]=bank[f'gone_{s}_{rank}']
        for w,clip in enumerate(pts):
            _,pairs,_=candidates(clip,16)
            out[f'patch_{k}_{w}']=np.array(patches(clip[0],pairs,z['movies'][w,0],z['empty']),np.uint8).reshape(-1,6,16,24)
            out[f'gap_{k}_{w}']=gap_features(clip[0],pairs,z['movies'][w,0],z['empty'])


@torch.inference_mode()
def pack(root,c):
    nets=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    out={};ids=[];bad=Counter()
    for rank in range(16):
        for at in range(1000):
            ident=426000000+c*200000+rank*1000+at
            try:
                views={(q,t,m):build(ident,c,rank,scale=scale,matched=True,touching=bool(t),outward=True,common_motion=bool(m))
                       for q,scale in enumerate((.85,1.15)) for t in (0,1) for m in (0,1)}
                break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((c,rank,bad))
        ids.append(ident)
        for (q,t,m),z in views.items():
            ref=views[q,t,0]
            np.testing.assert_array_equal(z['movies'][:,0],ref['movies'][:,0])
            np.testing.assert_array_equal(z['departures'],ref['departures'])
            np.testing.assert_allclose(z['material'],views[q,0,0]['material'],rtol=1.e-12,atol=0)
            if t:
                common=z['movies'] if m else z['movies'][:,:1]
                np.testing.assert_array_equal(common,np.broadcast_to(common[0],common.shape))
            if rank==0:
                np.savez_compressed(root/f'example-{c}-{q}-{t}-{m}.npz',movies=z['movies'],empty=z['empty'],departures=z['departures'])
            extract(out,z,rank,q,t,m,nets)
    np.savez_compressed(root/f'cell-{c}.npz',ids=ids,**out)
    (root/f'render-{c}.json').write_text(json.dumps(dict(rejected=bad))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('c',type=int)
    a=p.parse_args();pack(a.root,a.c)
