"""Qualify observed local color edits as pixel-level teaching signals for cap detection."""
import argparse
from collections import Counter
from pathlib import Path
import json

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from dense_motion.temporal_connection_held import HELD, networks, Reject
from dense_motion.four_cap_transfer import build_chain, partition, window
from dense_motion.two_groups import scene

PIGMENTS = ((.98,.04,.84,1.), (.04,.97,.15,1.))


def film(ident, c, rank, n, paint, coat, *, edit=False):
    return build_chain(ident,c,rank,(.85,1.15)[rank%2],bool((rank//2+c)%2),n,
                       graph='branch' if n==4 else None, paint_override=paint,
                       nudge=True,nudge_scale=.72,track_evidence=True,link_paint=coat,require_cap_visibility=not edit)


@torch.inference_mode()
def collect(root, c):
    root.mkdir(parents=True,exist_ok=True)
    detectors = [networks(root.parent/'mixed-paint-lesson', s, False)[0] for s in (0,1)]
    pair_stats, world_stats, ids, rejected = [], [], [], Counter()
    for rank in range(8):
        n = 3 + (rank+c)%2
        familiar = ((.95,.54,.12,1.), (.26,.90,.55,1.))[(rank+c)%2]
        colors = np.tile(familiar, (n,1))
        if (rank//2+c)%2:
            colors[:,:3] = HELD[[0,2]*2][:n]
        for attempt in range(500):
            ident = 471000000 + c*200000 + rank*1000 + attempt
            lum = np.dot(scene(ident,c).scene.box.color[:3],[.2126,.7152,.0722])
            gray = .98 if lum<.5 else .02
            try:
                variants = [film(ident,c,rank,n,colors,col) for col in (None,(gray,gray,gray,1.))]
                break
            except Reject as exc:
                rejected[str(exc)] += 1
        else:
            raise RuntimeError((c,rank,rejected))
        ids.append(ident)
        for q,z in enumerate(variants):
            coat = (gray,gray,gray,1.) if q else None
            def frames(scene):
                return scene['movies'][[0,-1]][:,[0,4]]
            original = frames(z)
            sham = frames(film(ident,c,rank,n,colors.copy(),coat))
            np.testing.assert_array_equal(sham,original)
            changed = []
            for cap in range(n):
                edits = []
                for pigment in PIGMENTS:
                    paint = colors.copy()
                    paint[cap] = pigment
                    edit = frames(film(ident,c,rank,n,paint,coat,edit=True))
                    edits.append(abs(edit.astype(np.int16)-original).max(-1)>10)
                changed.append(np.logical_or(*edits))
            labels = np.stack(changed,axis=2)
            actual = z['track_masks'][[0,-1]][:,[0,4]]
            keep = window(z)
            logits = [net(torch.from_numpy(original.reshape(-1,128,128,3))).numpy() for net in detectors]
            for w,t in np.ndindex(2,2):
                target, truth = labels[w,t], actual[w,t]
                overlap = (target&truth).sum((1,2))
                iou = overlap/(target|truth).sum((1,2))
                outside = (target&~truth).sum((1,2))
                for k in range(n):
                    pair_stats.append([ident,c,n,q,w,t,k,iou[k],overlap[k]/truth[k].sum(),outside[k],target[k].sum()])
                ok = (target.sum(0)<=1).all() and (target.sum((1,2))>=12).all()
                good = []
                delta = abs(original[w,t].astype(np.int16)-z['empty']).max(-1)>10
                for logit in logits:
                    masks = partition(logit[2*w+t],keep)[0]
                    masks = masks[(masks&delta).sum((1,2))>=.5*masks.sum((1,2))]
                    overlaps = (masks[:,None]&truth).sum((2,3))/(masks[:,None]|truth).sum((2,3))
                    a,b = linear_sum_assignment(-overlaps)
                    good.append(len(masks)==n and len(a)==n and (overlaps[a,b]>=.50).all())
                world_stats.append([ident,c,n,q,w,t,ok,0,*good])
            if rank==c==0:
                np.savez_compressed(root/f'example-{q}.npz',movies=original,labels=labels,physical=actual)
        print(c,rank,ident,sum(rejected.values()),flush=True)
    np.savez_compressed(root/f'{c}.npz',caps=pair_stats,worlds=world_stats,ids=ids)
    (root/f'audit-{c}.json').write_text(json.dumps(dict(ids=ids,rejected=rejected)))


def score(root):
    banks = [np.load(root/f'{c}.npz') for c in range(4)]
    ids=np.concatenate([a['ids'] for a in banks])
    assert len(ids)==len(set(ids))==32 and (ids//1000000==471).all()
    caps,worlds=[np.concatenate([a[k] for a in banks]) for k in ('caps','worlds')]
    out={}
    for c,q,t in np.ndindex(4,2,2):
        select=lambda x:x[(x[:,1]==c)&(x[:,3]==q)&(x[:,5]==t)]
        a=select(caps);b=select(worlds)
        assert len(b)==16 and len(a)==56
        out[f'{c}_{q}_{t}']=dict(qualified_caps=int((a[:,7]>=.8).sum()),total_caps=len(a),mean_iou=float(a[:,7].mean()),
            min_iou=float(a[:,7].min()),recall=float(a[:,8].mean()),external_pixels=int(a[:,9].sum()),
            usable_masks=int(b[:,6].sum()),worlds=len(b),sham_changed=int(b[:,7].sum()),native=b[:,8:].sum(0).astype(int).tolist())
    gate=all(v['qualified_caps']/v['total_caps']>=.95 and v['usable_masks']/v['worlds']>=.95 and v['sham_changed']==0 for v in out.values())
    (root/'final.json').write_text(json.dumps(dict(layouts=len(ids),conditions=out,qualified=gate),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--cell',type=int)
    a=p.parse_args()
    if a.cell is None:score(a.root)
    else:collect(a.root,a.cell)
