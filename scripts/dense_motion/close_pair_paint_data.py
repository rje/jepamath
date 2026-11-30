"""Physically matched close and wide pairs with independently held paint and motion-derived masks."""
import argparse
from collections import Counter
import colorsys
import json
from pathlib import Path

import numpy as np

from dense_motion.near_pair_film import film,window,Reject,motion_target
from motion_affinity.data import label_map


HELD=np.array([(.36,.57,.93),(.9,.36,.68),(.16,.70,.72),(.90,.34,.38)])


def color(cell,rank):
    rng=np.random.default_rng(449771+cell*100+rank)
    for _ in range(1000):
        sat=0. if rank%8==0 else rng.uniform(.12,.89)
        rgb=colorsys.hsv_to_rgb(rng.uniform(0,1),sat,rng.uniform(.51,.97))
        if np.linalg.norm(np.array(rgb)-HELD,axis=1).min()>.12:
            return (*rgb,1.)
    raise RuntimeError('No reserved-distance paint found')


def collect(root,c):
    records={k:[] for k in ('im','label','keep','ids','paint')}
    rejected=Counter();audit=[]
    for rank in range(48):
        paint=color(c,rank)
        for at in range(1800):
            ident=449000000+c*200000+rank*1000+(at//1000)*65000+at%1000
            try:
                variants=[film(ident,c,rank,paint_override=p) for p in (None,paint)]
                break
            except Reject as ex:rejected[str(ex)]+=1
        else:raise RuntimeError((c,rank,rejected))
        records['ids'].append(ident);records['paint'].append(paint)
        ims=[];ys=[];ws=[]
        for z,checked in variants:
            i=[];y=[];w=[]
            for arm in ('near','wide','rigid'):
                clips=z[arm];masks=np.stack([motion_target(v) for v in clips])
                np.testing.assert_array_equal(masks,z[arm+'_masks']);assert not (masks.sum(0)>1).any()
                i.append(clips[0,0]);y.append(label_map(masks).astype(np.uint8));w.append(window(z))
                audit.append(checked[arm]['min_iou'])
            ims.append(i);ys.append(y);ws.append(w)
        records['im'].append(ims);records['label'].append(ys);records['keep'].append(ws)
        print(c,rank,ident,sum(rejected.values()),flush=True)
    np.savez_compressed(root/'upload'/f'{c}.npz',**records)
    (root/f'cell-{c}.json').write_text(json.dumps(dict(ids=records['ids'],rejected=rejected,min_motion_iou=min(audit)))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('cell',type=int)
    a=p.parse_args();collect(a.root,a.cell)
