"""Physically paired tile movies for teaching the effect of removing one visual object."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label
from dense_motion.quantity_flat_tiles import movie,PALETTES


def run(home,bank=776,layouts=2):
    parent=home/'quantity-flat-772/provided-groups.json'
    if not parent.exists():return
    root=home/('quantity-tile-removals' if bank==776 else f'quantity-tile-removals-{bank}');root.mkdir(exist_ok=True)
    rows=[]
    for cell in (0,2):
        for k in range(layouts):
            ident=bank*1000000+cell*10000+k
            rng=np.random.default_rng([bank,cell,k])
            choice=np.random.default_rng([ident,831])
            empty=np.full((128,128,3),PALETTES[cell][0],dtype=np.uint8)
            full=[];reduced=[];minimum=128*128
            for n in np.repeat(np.arange(2,6),2):
                a,b=movie(rng,n,cell,empty,int(choice.integers(n)))
                for im,after in zip(a,b):
                    delta=abs(im.astype('i2')-after).max(axis=-1)>10
                    fg=abs(im.astype('i2')-empty).max(axis=-1)>10
                    cc,num=label(fg,np.ones((3,3)));assert num==n
                    selected=np.unique(cc[delta]);assert len(selected)==1 and selected[0]>0
                    np.testing.assert_array_equal(delta,cc==selected[0])
                    assert np.array_equal(after[delta],empty[delta]) and delta.sum()>=8
                    # Any changed antialiased boundary pixel must also revert exactly to background.
                    changed=np.any(im!=after,axis=-1)
                    assert np.array_equal(after[changed],empty[changed])
                    minimum=min(minimum,int(delta.sum()))
                full.append(a);reduced.append(b)
            np.savez_compressed(root/f'{ident}.npz',full=full,reduced=reduced,empty=empty)
            rows.append(dict(ident=ident,palette=cell,movies=len(full),minimum_changed_pixels=minimum))
    d=dict(qualified=True,teaching_palettes=[0,2],held_palettes=[1,3],rows=rows,pairs=sum(r['movies'] for r in rows))
    (root/'preflight.json').write_text(json.dumps(d,indent=2)+'\n')
    print(d)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('--extended',action='store_true');a=p.parse_args();run(a.home.resolve(),778 if a.extended else 776,24 if a.extended else 2)
