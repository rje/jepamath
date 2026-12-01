"""Check the whole-object limit of an RGB-derived foreground and local-link representation."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt,label
from dense_motion.quantity_pulse_movies import backgrounds
from dense_motion.quantity_removal_movies import movie,decode_regions


def components_from_targets(regions,stride):
    # With perfect same-region links, the components are exactly the eight-connected
    # pieces within each region ID. Ambiguous cells are excluded from the graph.
    sampled=np.stack([r[::stride,::stride] for r in regions])
    unique=sampled.sum(0)==1
    centers=[]
    for region in sampled:
        cc,n=label(region&unique,np.ones((3,3)))
        for piece in range(1,n+1):
            inside=cc==piece
            p=np.unravel_index(distance_transform_edt(inside).argmax(),inside.shape)
            centers.append([int(v)*stride for v in p])
    return centers


def run(package,out):
    bgs=backgrounds(package);draws=[]
    for seed in (49321,90247):
        rng=np.random.default_rng(seed);rows=[]
        for j in range(32):
            k=6+j%5;clip,bg,ids,_=movie(rng,bgs,k);regions,_=decode_regions(clip,bg)
            results=[]
            for stride in (4,2):
                pts=components_from_targets(regions,stride) if regions else []
                hits=[int(ids[y,x]) for y,x in pts]
                results.append(dict(complete=sorted(hits)==list(range(1,k+1)),ids=hits))
            rows.append(dict(k=k,grids=results))
        draws.append(dict(seed=seed,totals=[sum(r['grids'][i]['complete'] for r in rows) for i in (0,1)],rows=rows))
    selected=next((s for i,s in enumerate((4,2)) if all(d['totals'][i]>=.9*32 for d in draws)),None)
    (out/'region-grid.json').write_text(json.dumps(dict(strides=[4,2],selected=selected,draws=draws),separators=(',',':')))
    print(selected,[d['totals'] for d in draws])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('package',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    run(a.package,a.out)
