"""Score the archived pairing-off lesson on independent-stock area-balanced choices."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from cross_movie.lesson import net_from
from metric_geometry.score import vectors
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.transfer_sets import scene_partitions
from set_comparison.train import region_features
from resize_lesson.render import scene,box_tokens,hopper_px
from dense_motion.repaint_folded_predict import regions
from dense_motion.shared_ownership_predict import predict
from dense_motion.quantity_choices import summarize

ARMS=('frozen','shuffled','paired')


@lru_cache(maxsize=2)
def readers(home,seed):
    weights=[home/'visible-reservoir/results'/f'plain{seed}-side.pt',
             *[home/'paired-emptying/results'/f'{arm}-{seed}.pt' for arm in ARMS[1:]]]
    return load_detectors(home,seed),load_head(home/'mask-completion/results',seed,'appearance'),[net_from(p,'cpu').eval() for p in weights]


@torch.inference_mode()
def encode(args):
    panel,p=args;home=panel.parent;torch.set_num_threads(1)
    dest=panel/'pairing-replay'/p.name
    if dest.exists():return
    ident=int(p.stem);base=scene(ident,(ident%1000000)//10000)
    box=box_tokens(base);hopper,ring=hopper_px(base,128,8)
    with np.load(p) as z:movies,keep,empty=(z[k] for k in ('clips','keep','empty'))
    np.testing.assert_array_equal(keep,box.repeat(8,0).repeat(8,1)&~hopper)
    info=dict(box=box,hopper=hopper,ring=ring,empty=empty)
    with np.load(panel/'groups'/p.name) as z:expected=z['sizes']
    out=[];counts=[]
    imgs=movies[:,1][:,[0,4]].reshape(-1,128,128,3)
    for s in (0,1):
        nets,final,heads=readers(home,s)
        grid,original=scene_partitions(imgs,info,nets,final);reg=[]
        for k in range(8):
            clip=movies[k,1];answers=predict(home/'shared-ownership',clip,empty,keep,s)
            masks,_=regions(home,clip,empty,keep,s)
            for d,ans in enumerate(answers):
                pieces=masks[d*4];g=np.asarray(ans['region_groups'])
                xy=np.array([np.argwhere(m).mean(0) for m in pieces]).reshape(-1,2)
                np.testing.assert_allclose(xy,np.asarray(ans['row_column_centers']).reshape(-1,2))
                merged=np.array([pieces[g==j].any(0) for j in np.unique(g)]).reshape(-1,128,128)
                assert len(merged)==expected[k,s,d]
                reg.append(merged)
        views=[];ns=[]
        for partitions in (original,reg):
            rows=region_features(grid,partitions);length=torch.tensor([len(x) for x in rows])
            x=pad_sequence(rows,batch_first=True);mask=torch.arange(x.shape[1])<length[:,None]
            views.append(np.stack([vectors(h,(x,mask)).numpy().reshape(8,2,32) for h in heads],axis=2))
            ns.append(length.numpy().reshape(8,2))
        counts.append(np.stack(ns,axis=2));out.append(np.stack(views,axis=2))
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,emb=np.stack(out,axis=2),sizes=np.stack(counts,axis=2));tmp.replace(dest)


def run(panel):
    panel=panel.resolve();(panel/'pairing-replay').mkdir(exist_ok=True)
    with np.load(panel/'choices.npz') as z:ids,t=z['ids'],z['trials']
    paths=[panel/'films'/f'{i}.npz' for i in ids]
    with ProcessPoolExecutor(4) as pool:list(pool.map(encode,[(panel,p) for p in paths]))
    hs=[];sizes=[];outlines=[];_,i,k,j,a,l,b,n,m,f=t.T
    for p in paths:
        with np.load(panel/'pairing-replay'/p.name) as z:hs.append(z['emb']);sizes.append(z['sizes'])
        with np.load(p) as z:
            fg=(abs(z['clips'][:,1,[0,-1]].astype('i2')-z['empty']).max(-1)>10)&z['keep']
        fg=np.pad(fg,((0,0),(0,0),(1,1),(1,1)))
        outlines.append((fg[...,1:,:]!=fg[...,:-1,:]).sum((-1,-2))+(fg[...,:,1:]!=fg[...,:,:-1]).sum((-1,-2)))
    h=np.stack(hs);v=np.stack(sizes);o=np.stack(outlines)
    margin=((h[i,k,0]-h[l,b,1])**2).sum(-1)-((h[i,k,0]-h[j,a,1])**2).sum(-1)
    area_outline=(f==0)&(abs(o[i,k,0]-o[l,b,1])<abs(o[i,k,0]-o[j,a,1]))
    tally=abs(v[i,k,0]-v[l,b,1])-abs(v[i,k,0]-v[j,a,1])
    scores=summarize(t,margin);sub=summarize(t[area_outline],margin[area_outline])
    bl=t[:,0];blocks=np.unique(bl);cells=np.array([ids[i[bl==g][0]]//10000 for g in blocks])
    rng=np.random.default_rng(682)
    draws=np.concatenate([rng.choice(np.flatnonzero(cells==c),(5000,(cells==c).sum())) for c in np.unique(cells)],axis=1)
    size=np.array([[len(set(zip(i[(bl==g)&(n==y)],k[(bl==g)&(n==y)]))) for y in range(2,6)] for g in blocks])
    means=np.array([summarize(t[bl==g],margin[bl==g]) for g in blocks])
    boot=(size[...,None,None,None]*means)[draws].sum(1)/size[draws].sum(1)[...,None,None,None]
    gap=scores[:,:,1,2,None]-scores[:,:,1,:2]
    interval=np.quantile((boot[:,:,:,1,2,None]-boot[:,:,:,1,:2]).mean(1),[.025,.975],axis=0)
    check=dict(absolute=bool((scores[:,:,1,2]>=.80).all()),both_wrong=bool((sub[:,:,1,2]>=.75).all()),
               gain=bool((gap.mean(0)>=.05).all()),paired_interval=bool((interval[0]>0).all()))
    gate=json.loads((panel/'outline.json').read_text())['adequate']
    r=dict(qualified=all(check.values()) and gate,checks=check,outline_adequate=gate,axes='quantity, seed, region pipeline (original, shared), head (frozen, shuffled, paired)',
           scores=scores.tolist(),both_wrong=sub.tolist(),tally=summarize(t,tally).tolist(),mean_gain=gap.mean(0).tolist(),
           gain_interval=interval.tolist(),score_interval=np.quantile(boot,[.025,.975],axis=0).tolist(),layouts=len(ids),trials=len(t))
    (panel/'pairing-results.json').write_text(json.dumps(r,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel',type=Path)
    run(p.parse_args().panel)
