"""Attach the frozen readers' per-pair evidence to single-movie ownership examples."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.repaint_extra_links import forest
from dense_motion.repaint_folded_predict import observe,endpoint_features,final_to_initial
from dense_motion.repaint_folded_transfer import trained
from dense_motion.native_marker_recovery import readers
from dense_motion.repaint_forecast_pixels import encoded
from dense_motion.repaint_pixel_fit import fitted as pixel_head,predictions
from dense_motion.shared_ownership_fit import logits as shared_logits
from dense_motion.shared_ownership_features import features
from dense_motion.shared_ownership_pack import clips
from dense_motion.two_weak_probes import components


def legacy_table(row,prior,motion):
    n=len(row['centers']);pair=row['pair'];a,b=pair.T
    order=np.argsort(-prior,kind='stable');possible=forest(n,pair,order)
    _,group=components(n,pair[possible & (motion>0)])
    tab=np.zeros((n,n,25),np.float32)
    tab[:,:,0]=2*(group[:,None]==group).astype(float)-1
    tab[a,b,1:6]=np.column_stack((np.ones(len(a)),possible,np.tanh(motion/8),np.tanh(prior/8),
                                  1-np.argsort(order)/max(1,len(order)-1)))
    tab[a,b,8:]=np.arcsinh(row['x'])
    tab[b,a]=tab[a,b]
    # On a forest the least confident edge on the path determines whether two regions are joined.
    paths=np.full((n,n),-np.inf);i,j=pair[possible].T
    paths[i,j]=paths[j,i]=motion[possible]
    np.fill_diagonal(paths,np.inf)
    for k in range(n):
        paths=np.maximum(paths,np.minimum(paths[:,k,None],paths[None,k,:]))
    tab[:,:,6]=np.tanh(paths/8)
    return tab


@torch.inference_mode()
def observe_evidence(home,clip,empty,keep,seed,banks):
    pos,weighted,contrast=observe(home,clip,empty,keep,seed)
    rows=endpoint_features(pos,weighted,contrast)
    track=final_to_initial(pos)
    motion=readers(home)[0][seed]
    initial={}
    output=[]
    for d,row in enumerate(rows):
        step=(1,-1)[d];centers=pos[::step]
        pair,x=features(clip[::step],empty,keep,centers)
        x=x.astype(np.float16)
        if not d or track is None:
            native=motion(torch.from_numpy(row['x'])).numpy()
            if not d:raw,visible=encoded(clip,empty,pos,row['pair'])
        l=[];scores=[]
        for bank in banks:
            if d and track is not None:
                table=initial[bank][track[:,None],track]
            else:
                mat,=trained(home/'repaint-folded-teaching',(bank,),seed,'material')
                prior=mat(torch.from_numpy(row['prior_x'])).numpy()
                move=predictions(pixel_head(home/'repaint-forecast-pixels',bank,seed,'movie'),raw,native,visible) if not d else native
                table=legacy_table(row,prior,move)
                if not d:initial[bank]=table
            v=table[tuple(pair.T)].copy();v[:,7]=float(track is not None)
            l.append(v.astype(np.float16))
            scores.append(shared_logits(home/'shared-ownership',(bank,),seed,'mixed_movie',x))
        output.append((centers[0],pair,x,np.stack(l,axis=1),np.stack(scores,axis=1)))
    return output


def pack(root,family,path):
    torch.set_num_threads(1);home=root.parent
    dest=root/'evidence'/family/(path.stem+'.npz')
    if dest.exists():return
    banks=(1226-int(family[-3:]),) if family in ('folded612','folded614') else (612,614)
    chunks=[];keys=[];meta=[];owners=[];labels=[];p_end=r_end=0
    for key,clip,empty,keep,ids,num in clips(home,family,path):
        for s in (0,1):
            for d,(pos,pairs,x,legacy,shared) in enumerate(observe_evidence(home,clip,empty,keep,s,banks)):
                xy=np.rint(pos).astype(int).reshape(-1,2);target=ids[d][tuple(xy.T)]
                a,b=target[pairs].T;y=np.where((a>0)&(b>0),a==b,-1).astype(np.int8)
                labels.append(y);owners.append(target.astype(np.int16));chunks.append((x,legacy,shared))
                p_end+=len(y);r_end+=len(target);meta.append((p_end,r_end,num));keys.append((*key,s,d))
    x,legacy,shared=[np.concatenate(v) for v in zip(*chunks,strict=True)]
    assert np.isfinite(legacy).all() and np.isfinite(shared).all()
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,x=x,legacy=legacy,shared=shared.astype(np.float16),key=keys,meta=meta,
                        banks=banks,owners=np.concatenate(owners),y=np.concatenate(labels))
    tmp.replace(dest)


def run(root,training):
    home=root.parent
    if training:
        assert json.loads((root/'source-quality.json').read_text())['qualified']
        groups={k:sorted((root/'packed'/k).glob('*.npz')) for k in ('mixed_train','cylinder_train','folded658')}
        for f,sub in [('mixed_train','mixed'),('cylinder_train','cylinders')]:
            groups[f]=[root/sub/p.name for p in groups[f]]
    else:
        groups={'mixed_dev':sorted((home/'mixed-whole-bodies').glob('[0-9]*.npz')),
            'cylinder_dev':sorted((home/'original-count-transfer').glob('[0-9]*.npz')),
            **{f'folded{b}':sorted((home/'repaint-forecast-pixels'/str(b)).glob('*.npz')) for b in (612,614)}}
    for f in groups:(root/'evidence'/f).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        jobs=[pool.submit(pack,root,f,p) for f in groups for p in groups[f]]
        for job in jobs:job.result()
    print({f:len(paths) for f,paths in groups.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--training',action='store_true')
    a=p.parse_args();run(a.root,a.training)
