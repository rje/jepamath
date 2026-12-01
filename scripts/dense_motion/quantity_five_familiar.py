"""Confirm the transfer from a three-start worked example to a five-start sign."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_range_score import load_panel, score
from dense_motion.quantity_card_binding import balanced_weights, credit
from dense_motion.quantity_compose_shapes import prepare_lessons
from dense_motion.quantity_operator_fit import AffineUpdate


@torch.inference_mode()
def run(root):
    score(root,726,include_operator=False)
    if not (root/'perception.json').exists() or not json.loads((root/'perception.json').read_text())['qualified']:
        return
    torch.set_num_threads(1)
    ids,features,_,_=load_panel(root)
    cells=(ids%1000000)//10000
    local=np.stack([features[i:i+2,rank::2,0].mean(0) for i in range(0,len(ids),2) for rank in range(2)])
    prev,check=prepare_lessons(root.parent/'quantity-operation-sign-lessons',718)
    assert check['qualified']
    old,labels,_,oldcells=prev
    old=np.take_along_axis(old,labels[:,:,None,None],axis=1)
    names=('three_start','shuffled_three_start','six_start','actual_card')
    block_count=len(cells)//2
    block_cells=cells[::2]
    hits=np.zeros((block_count,block_count,2,len(names),3))
    valid=block_cells[:,None]!=block_cells
    for seed in (0,1):
        nets=[]
        for arm in ('proper','shuffled'):
            net=AffineUpdate().eval()
            net.load_state_dict(torch.load(root.parent/'quantity-affine-operator/results'/f'{seed}-{arm}.pt',map_location='cpu',weights_only=True))
            nets.append(net)
        for i,x in enumerate(local[:,:,seed]):
            x=torch.as_tensor(x,dtype=torch.float32)
            teach=torch.as_tensor(old[oldcells!=cells[i],:,seed],dtype=torch.float32)
            q=x[1].expand_as(teach[:,1])
            ix=np.flatnonzero(cells!=cells[i])
            # Squared-distance readout is invariant to permutation of the candidate glyph IDs.
            cand=local[ix,:,seed]
            for method in range(len(names)):
                success=[]
                for direction in (-1,1):
                    if method<2:
                        pred=nets[method](teach[:,1],teach[:,1+direction],q)
                    elif method==2:
                        pred=nets[0](x[2],x[2+direction],x[1])[None]
                    else:
                        pred=x[1+direction][None]
                    dist=((pred.numpy()[:,None,None]-cand)**2).sum(-1)
                    success.append(credit(dist,2)[:,:,1+direction])
                outcome=np.stack([*success,success[0]*success[1]],axis=-1).mean(0)
                np.add.at(hits[:,:,seed,method],(np.full(len(ix),i//2),ix//2),outcome/4)
    point=hits[valid].mean(0)
    rng=np.random.default_rng(7263)
    w=balanced_weights(block_cells,rng)[:,:,None]*balanced_weights(block_cells,rng)[:,None,:]*valid
    w=w/w.sum((1,2),keepdims=True)
    boot=np.tensordot(w,hits,axes=((1,2),(0,1)))
    passed=bool((point[:,0,:2]>=.75).all() and (point[:,0,2]>=.65).all() and (point[:,0,2]-point[:,1,2]>=.20).all())
    results=dict(qualified=passed,methods=names,axes='seed, method, departure/arrival/both',scores=point.tolist(),
                 interval=np.quantile(boot,[.025,.975],axis=0).tolist(),layouts=len(ids),blocks=block_count)
    (root/'confirmation.json').write_text(json.dumps(results,indent=2)+'\n')
    np.savez_compressed(root/'confirmation-layouts.npz',hits=hits,valid=valid,block_cells=block_cells)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    run(p.parse_args().root.resolve())
