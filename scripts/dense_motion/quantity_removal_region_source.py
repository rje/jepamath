"""Measure dense supervision in the same RGB films and fit to previous point targets."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from dense_motion.quantity_pulse_movies import backgrounds
from dense_motion.quantity_removal_movies import movie,decode_regions
from dense_motion.quantity_real_vote_fit import peaks
from dense_motion.quantity_removal_vote_exam import load


@torch.inference_mode()
def fit_check(out):
    torch.set_num_threads(1)
    with np.load(out/'upload/removal.npz') as f:
        x=torch.tensor(f['images']).permute(0,3,1,2).float()/255
        bg=torch.tensor(f['empty']).permute(0,3,1,2).float()/255
        pts=f['points']
    seeds=[]
    for seed in (0,1):
        nets=load(out/'results'/f'{seed}-aligned.pt')
        rows=[]
        for start in range(0,len(x),32):
            for j,score in enumerate(nets(x[start:start+32],bg[start:start+32]).numpy()):
                real=np.argwhere(pts[start+j]);detected=peaks(score)
                if len(real)==len(detected) and len(real):
                    d=cdist(real,detected,metric='chebyshev')
                    a,b=linear_sum_assignment(d>1)
                    near=bool((d[a,b]<=1).all());exact={tuple(p) for p in real}==set(map(tuple,detected))
                else:exact=near=len(real)==len(detected)==0
                rows.append(dict(k=len(real),exact=exact,near=near))
        seeds.append(rows)
    return seeds


def run(package,out):
    bgs=backgrounds(package);draws=[]
    for seed in (301624,778320):
        rng=np.random.default_rng(seed);rows=[]
        for j in range(32):
            k=6+j%5;clip,bg,ids,_=movie(rng,bgs,k);regions,_=decode_regions(clip,bg)
            items=[ids==i+1 for i in range(k)]
            iou=np.array([[(reg&m).sum()/max(1,(reg|m).sum()) for m in items] for reg in regions]).reshape(-1,k)
            a,b=linear_sum_assignment(-iou);assigned=np.zeros(k);assigned[b]=iou[a,b]
            rows.append(dict(k=k,n_regions=len(regions),iou=assigned.tolist(),whole=len(regions)==k and bool((assigned>=.75).all()),
                             grid_reaches_all=all(r[::4,::4].any() for r in items)))
        draws.append(dict(seed=seed,pass_count=sum(r['whole'] for r in rows),n=len(rows),mean_iou=float(np.mean([i for r in rows for i in r['iou']])),rows=rows))
    fits=fit_check(out);ok=all(v['pass_count']/v['n']>=.9 for v in draws)
    (out/'region-source.json').write_text(json.dumps(dict(qualified=ok,draws=draws,training=fits),separators=(',',':')))
    print('dense',[(v['pass_count'],v['n'],v['mean_iou']) for v in draws],'qualified',ok)
    print('train crowded',[(sum(r['exact'] for r in s if r['k']>=6),sum(r['near'] for r in s if r['k']>=6),sum(r['k']>=6 for r in s)) for s in fits])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('package',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    run(a.package,a.out)
