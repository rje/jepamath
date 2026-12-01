"""Build wider moving stocks and test frozen visual quantity retrieval for four through seven."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from resize_lesson.render import Reject, build, trajectory
from dense_motion.quantity_pairing_replay import readers
from dense_motion.repaint_folded_predict import regions
from dense_motion.shared_ownership_predict import predict
from metric_geometry.score import vectors
from pixel_detail.transfer_sets import scene_partitions
from set_comparison.train import region_features


def paths(rng,n,inner):
    for _ in range(64):
        xy,r=trajectory(rng,n,inner)
        center=xy.mean(1,keepdims=True)
        xy=center+1.28*(xy-center)
        if np.all(abs(xy)+np.maximum(r[0],r)[:,:,None]+.003<inner):
            return (xy,xy),(np.broadcast_to(r[0],r.shape),r)
    raise Reject('wider path crosses tray boundary')


def render(args):
    root,bank,c,k,first=args
    ident=bank*1000000+10000*c+k
    p=root/'films'/f'{ident}.npz'
    if p.exists() or p.with_suffix('.rejected').exists():
        return
    try:
        data,meta,movies=build(ident,c,True,paths=paths,stock_counts=np.repeat(np.arange(first,first+4),2))
    except Reject as exc:
        p.with_suffix('.rejected').write_text(str(exc))
        return
    tmp=p.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,clips=np.stack(movies)[:,1,::4],core=meta['core'],
                        **{key:data[key] for key in ('empty','box','hopper','ring')})
    tmp.replace(p)


@torch.inference_mode()
def measure_clips(home,clips,info,pre_readout=False):
    keep=info['box'].repeat(8,0).repeat(8,1)&~info['hopper']
    imgs=clips[:,[0,-1]].reshape(-1,128,128,3)
    areas=np.sum((np.abs(imgs.astype('i2')-info['empty']).max(-1)>10)&keep,axis=(-1,-2))
    emb=[];sizes=[];sums=[]
    for seed in (0,1):
        nets,head,hs=readers(home,seed)
        grid,_=scene_partitions(imgs,info,nets,head)
        groups=[]
        for clip in clips:
            ans=predict(home/'shared-ownership',clip,info['empty'],keep,seed)
            masks,_=regions(home,clip,info['empty'],keep,seed)
            for frame,row in zip((0,4),ans,strict=True):
                ids=np.asarray(row['region_groups'])
                groups.append(np.asarray([masks[frame][ids==i].any(0) for i in np.unique(ids)]).reshape(-1,128,128))
        rows=region_features(grid,groups)
        length=torch.tensor([len(item) for item in rows])
        x=pad_sequence(rows,batch_first=True)
        mask=torch.arange(x.shape[1])<length[:,None]
        captured=[]
        handle=None
        if pre_readout:
            handle=hs[2].set_net.register_forward_pre_hook(lambda _module, inputs: captured.append(inputs[0].clone()))
        try:
            emb.append(vectors(hs[2],(x,mask)).numpy().reshape(len(clips),2,32))
        finally:
            if handle is not None:handle.remove()
        if captured:sums.append(torch.cat(captured).double().numpy().reshape(len(clips),2,48))
        sizes.append(length.numpy().reshape(len(clips),2))
    result=dict(emb=np.stack(emb,axis=2),counts=np.stack(sizes,axis=2),area=areas.reshape(len(clips),2))
    if pre_readout:result['summed']=np.stack(sums,axis=2)
    return result


@torch.inference_mode()
def extract(args, pre_readout=False):
    root,ident=args
    folder='sum-features' if pre_readout else 'features'
    out=root/folder/f'{ident}.npz'
    if out.exists():
        return
    torch.set_num_threads(1)
    with np.load(root/'films'/out.name) as source:
        clips=source['clips']
        info={key:source[key] for key in ('empty','box','hopper','ring')}
    result=measure_clips(root.parent,clips,info,pre_readout)
    if pre_readout:
        with np.load(root/'features'/out.name) as prior:
            np.testing.assert_allclose(result['emb'],prior['emb'],rtol=1e-6,atol=1e-9)
    tmp=out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**result)
    tmp.replace(out)


def prepare(root,bank,first=4,draws=12,per_cell=6):
    (root/'films').mkdir(parents=True,exist_ok=True)
    (root/'features').mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(render,[(root,bank,c,k,first) for c,k in np.ndindex(4,draws)]))
    selected=[];counts=[]
    for c in range(4):
        ids=[bank*1000000+10000*c+k for k in range(draws)]
        valid=[i for i in ids if (root/'films'/f'{i}.npz').exists()]
        selected.extend(valid[:per_cell]);counts.append(len(valid))
    check=dict(qualified=min(counts)>=per_cell,usable=counts,selected=selected)
    (root/'admission.json').write_text(json.dumps(check,indent=2)+'\n')
    if not check['qualified']:
        return
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(extract,[(root,i) for i in selected]))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('bank',type=int)
    a=p.parse_args()
    prepare(a.root.resolve(),a.bank)
