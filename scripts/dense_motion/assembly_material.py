"""Hold both material and colored cap areas fixed while varying physical connectivity."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from dense_motion.three_cap_assembly import build,record,load,Reject

@torch.inference_mode()
def pack(root,c,base=419):
    home=next(d for d in root.resolve().parents if (d/'near-pair-fit').is_dir())
    nets=[load(home/'near-pair-fit',s,'near') for s in (0,1)]
    banks=[dict(ids=[],material=[],image_area=[],physical=[]) for _ in range(2)]
    folders=[root/'small',root/'large']
    for d in folders:d.mkdir(parents=True,exist_ok=True)
    bad=Counter()
    for rank in range(16):
        for at in range(2000):
            i=base*1000000+200000*c+1000*rank+(at//1000)*70000+at%1000
            try:variants=[build(i,c,rank,scale=q,matched=True) for q in (.85,1.15)];break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((c,rank,bad))
        factor=1.15/.85
        np.testing.assert_allclose(variants[1]['material']/variants[0]['material'],
                                   np.broadcast_to([factor**2,factor**3]*2,(4,5,4)),rtol=1e-12)
        for z,d,out in zip(variants,folders,banks,strict=True):
            if rank==0:np.savez_compressed(d/f'example-{c}.npz',**z)
            out['ids'].append(i)
            for k in ('material','physical','image_area'):out[k].append(z[k])
            record(out,z,rank,nets)
    for out,d in zip(banks,folders,strict=True):np.savez_compressed(d/f'cell-{c}.npz',**out)
    (root/f'render-{c}.json').write_text(json.dumps(dict(rejected=bad))+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('camera',type=int)
    p.add_argument('--base',type=int,default=419)
    a=p.parse_args();pack(a.root,a.camera,a.base)
