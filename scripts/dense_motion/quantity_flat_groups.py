"""Give the frozen number readout the visible groups on the failed transfer movies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label
import torch
from torch.nn.utils.rnn import pad_sequence

from dense_motion.quantity_flat_exam import decks,read
from dense_motion.quantity_pairing_replay import readers
from metric_geometry.score import vectors
from pixel_detail.transfer_sets import scene_partitions
from set_comparison.train import region_features


@torch.inference_mode()
def measure(args):
    home,ident=args;root=home/'quantity-flat-772';torch.set_num_threads(1)
    with np.load(root/f'{ident}.npz') as z:
        images=z['clips'][:,[0,-1]].reshape(-1,128,128,3);info={k:z[k] for k in ('empty','hopper','ring','box')}
    with np.load(home/'quantity-unit-code/results/unit.npz') as z:w=z['w'][:,:,0]
    groups=[]
    for frame in images:
        fg=(abs(frame.astype('i2')-info['empty']).max(-1)>10)&info['box'].repeat(8,0).repeat(8,1)
        cc,n=label(fg,np.ones((3,3)));groups.append(np.array([cc==i for i in range(1,n+1)]))
    size=np.array(list(map(len,groups)))
    np.testing.assert_array_equal(size,np.repeat(np.arange(2,9),4))
    result=[]
    for seed in (0,1):
        nets,head,hs=readers(home,seed);grid,_=scene_partitions(images,info,nets,head)
        rows=region_features(grid,groups);x=pad_sequence(rows,batch_first=True)
        mask=torch.arange(x.shape[1])<torch.tensor(size)[:,None]
        capture=[]
        h=hs[2].set_net.register_forward_pre_hook(lambda _,inputs:capture.append(inputs[0].clone()))
        try:vectors(hs[2],(x,mask))
        finally:h.remove()
        result.append(torch.cat(capture).double().numpy()@w[seed])
    return np.stack(result,axis=-1).reshape(7,2,2,2)


def run(home):
    root=home/'quantity-flat-772'
    gate=json.loads((root/'perception.json').read_text())
    if gate['qualified']:return
    ids,old,area,_=read(home,772)
    with ProcessPoolExecutor(4) as pool:v=np.stack(list(pool.map(measure,[(home,i) for i in ids])))
    mem,_,order,cells=decks(v,area,ids,772)
    ordered=mem[np.arange(len(mem))[:,None],order]
    scores=[]
    for i,ident in enumerate(ids):
        others=ordered[cells!=(ident%1000000//10000)].transpose(0,2,1)
        d=abs(v[i,:,:,:,None,:,None]-others[None,None,None,:,:,:])
        winner=d==d.min(-1,keepdims=True)
        card=np.arange(7)[:,None,None,None,None,None]
        scores.append((np.take_along_axis(winner,card,axis=-1)[...,0]/winner.sum(-1)).mean(axis=(1,2,3)))
    expected=np.arange(2,9)[None,:,None,None,None]
    d=dict(accuracy=np.mean(scores,axis=0).tolist(),mae=abs(v-expected).mean(axis=(0,2,3)).tolist(),
           exact_group_count=True,layouts=len(ids))
    (root/'provided-groups.json').write_text(json.dumps(d,indent=2)+'\n')
    print('provided groups',np.round(d['accuracy'],3).tolist(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);run(p.parse_args().home.resolve())
