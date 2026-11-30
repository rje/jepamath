"""Separate native detection, background filtering, and RGB order on the matched paint panel."""
import argparse
from itertools import product
from pathlib import Path
import json
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from dense_motion.conditional_image_data import BLUE
from dense_motion.third_group_data import build,load,partition,window
from dense_motion.chain_length_score import describe,draws


def match(masks,truth):
    centers=np.array([np.argwhere(m).mean(0) for m in masks]).reshape(-1,2)
    if not len(centers):return [0,0,0]
    dist=cdist(centers,truth)
    # Maximize the number within tolerance first, then minimize distance.
    a,b=linear_sum_assignment(np.where(dist<=4,dist,1000.))
    hits=int(np.count_nonzero(dist[a,b]<=4))
    return [hits,len(masks)-hits,len(masks)]


@torch.inference_mode()
def scan(root,c):
    home=root.parent;source=home/'conditional-image/crowd'
    ids=json.loads((source/f'cell-{c}.json').read_text())['ids']
    nets=[load(home/'near-pair-fit',s,'near') for s in (0,1)]
    out={};np.testing.assert_equal(len(ids),16)
    for rank,ident in enumerate(ids):
        for paint in ('held','blue'):
            z=build(ident,c,rank,direction=1,balanced=True,paint_override=BLUE if paint=='blue' else None)
            image=z['movies3'][-1,0];empty=z['empty'];truth=z['physical3'][-1]
            delta=abs(image.astype(np.int16)-empty).max(-1)>10
            for transform in ('original','swap'):
                img=np.ascontiguousarray(image if transform=='original' else image[:,:,::-1])
                for s,net in enumerate(nets):
                    masks=partition(net(torch.from_numpy(img[None])).numpy()[0],window(z))[0]
                    keep=(masks&delta).sum((1,2))>=.5*masks.sum((1,2))
                    for phase,ms in [('partition',masks),('filtered',masks[keep])]:
                        k=f'{s}_{paint}_{transform}_{phase}';out.setdefault(k,[]).append(match(ms,truth))
                    if c==rank==s==0:
                        np.savez_compressed(root/f'example-{paint}-{transform}.npz',image=img,empty=empty if transform=='original' else empty[:,:,::-1],masks=masks[keep],truth=truth)
    np.savez_compressed(root/f'cell-{c}.npz',ids=ids,**out)


def aggregate(root):
    files=[np.load(root/f'cell-{c}.npz') for c in range(4)]
    rd=draws(4,16,446613);out={};archive={k:np.concatenate([f[k] for f in files]) for k in files[0]}
    assert len(set(archive['ids']))==64 and (archive['ids']//1000000==446).all()
    old=json.loads((root.parent/'conditional-image/detector-paint.json').read_text())
    for k,v in archive.items():
        if k=='ids':continue
        s,paint,trans,phase=k.split('_')
        hits,extra,n=v.T
        complete=(hits==6)&(extra==0)
        if trans=='original' and phase=='filtered':
            assert int((n==6).sum())==old[f'{s}_{paint}_3']['observed']
        out[k]=dict(complete=describe(complete,rd),all_six=describe(hits==6,rd),recall=describe(hits/6,rd),extra=describe(extra,rd))
    for s,paint in product((0,1),('held','blue')):
        a,b=[archive[f'{s}_{paint}_{t}_filtered'] for t in ('swap','original')]
        def exact(v):return ((v[:,0]==6)&(v[:,1]==0)).astype(float)
        out[f'{s}_{paint}_paired_swap']=describe(exact(a)-exact(b),rd)
    np.savez_compressed(root/'layouts.npz',**archive);(root/'results.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int)
    a=p.parse_args()
    if a.cell is not None:scan(a.root,a.cell)
    else:aggregate(a.root)
