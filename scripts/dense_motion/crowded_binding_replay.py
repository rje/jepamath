"""Reconstruct full trial trajectories to audit held candidate features and physical grouping."""
import argparse
from pathlib import Path
import numpy as np
import torch
from dense_motion.two_groups import build,load,partition,window
from dense_motion.crowded_binding_data import candidates

@torch.inference_mode()
def run(root,c):
    held=root/'held';nets=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    stored=[np.load(held/f'{c}-{s}.npz') for s in (0,1)]
    ids=stored[0]['ids'];np.testing.assert_array_equal(ids,stored[1]['ids'])
    rows={'ids':ids,'physical':[]}
    original=[{tuple(k):v for k,v in zip(z['key'],z['x'],strict=True)} for z in stored]
    for rank,ident in enumerate(ids):
        z=build(ident,c,rank,varied_axes=True)
        rows['physical'].append(np.stack([np.argwhere(m).mean(0) for m in z['masks'][:,:,0].reshape(-1,128,128)]).reshape(2,4,4,2))
        ims=z['movies'].reshape(-1,128,128,3)
        ch=abs(ims.astype(np.int16)-z['empty']).max(-1)>10
        for s,net in enumerate(nets):
            loc=[]
            for logits,change in zip(net(torch.from_numpy(ims)).numpy(),ch,strict=True):
                masks=partition(logits,window(z))[0]
                masks=masks[(masks&change).sum((1,2))>=.5*masks.sum((1,2))]
                loc.append(np.array([np.argwhere(m).mean(0) for m in masks]).reshape(-1,2))
            pts=np.full((40,max(map(len,loc)),2),np.nan)
            for j,v in enumerate(loc):pts[j,:len(v)]=v
            pts=pts.reshape(2,4,5,-1,2)
            rows[f'{s}_{rank}']=pts[None]
            for d in range(2):
                for w in range(4):
                    _,pairs,xx=candidates(pts[d,w])
                    for (a,b),x in zip(pairs,xx,strict=True):
                        np.testing.assert_array_equal(original[s].pop((ident,d,w,a,b)),x)
    assert not original[0] and not original[1]
    dest=root/'replay';dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/f'cell-{c}.npz',**rows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('camera',type=int)
    a=p.parse_args();run(a.root,a.camera)
