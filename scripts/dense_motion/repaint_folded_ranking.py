"""Use frozen learned neighbor rankings to remove cycles from positive candidate links."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.group_consistency import correct
from dense_motion.repaint_extra_links import forest
from dense_motion.repaint_folded_transfer import load_rows, trained


@torch.inference_mode()
def one(path, other):
    torch.set_num_threads(1)
    rows=load_rows(path)
    ident=int(path.name.split('.')[0])
    flags=np.ones((2,2,2,2,2,4),bool)
    removed=np.zeros((2,2,2,2,4,3),int)
    for s in (0,1):
        group=[(key,r) for key,r in rows.items() if key[4]==s]
        counts=np.array([len(r['pair']) for _,r in group])
        cuts=counts.cumsum()[:-1]
        logits=[]
        for head,key in (('material','prior_x'),('movement','x')):
            x=torch.from_numpy(np.concatenate([r[key] for _,r in group]))
            net,=trained(path.parent.parent,(other,),s,head)
            logits.append(np.split(net(x).numpy(),cuts))
        for ((g,a,q,_,_,_,_),r),prior,motion in zip(group,*logits,strict=True):
            possible=prior>0
            indices=np.flatnonzero(possible)
            pairs=r['pair'][indices]
            # Assign fixed independent priorities to region-index pairs within a layout.
            # Restricting to its positive subset preserves the same priorities across worlds.
            rng=np.random.default_rng([ident,s,r['n']])
            priorities=rng.random((r['n'],r['n']))
            spatial=r['x'][indices,0]
            orderings=(-prior[indices],spatial,priorities[tuple(pairs.T)])
            masks=[possible]
            for scores in orderings:
                retain=forest(r['n'],pairs,np.argsort(scores,kind='stable'))
                allowed=np.zeros_like(possible)
                allowed[indices[retain]]=True
                masks.append(allowed)
            assert len({m.sum() for m in masks[1:]}) == 1
            for i,mask in enumerate(masks):
                drop=possible&~mask
                removed[g,a,s,q,i]+=[(drop&(r['prior_y']==v)).sum() for v in (0,1)]+[(drop&~np.isfinite(r['prior_y'])).sum()]
                for j,joins in enumerate((r['frozen_join'],motion>0)):
                    flags[g,a,s,q,j,i]&=correct(r,joins&mask)
    return flags,removed


def run(root):
    decision=json.loads((root/'training.json').read_text())
    assert not decision['qualifies']
    prior=json.loads((root/'attribution.json').read_text())
    assert prior['intervention_priorities'][0]
    studies={};ok=np.ones(2,bool);worst=np.ones(2)
    for p,other in ((612,614),(614,612)):
        paths=sorted((root/str(p)).glob('*.pkl.gz'))
        with ProcessPoolExecutor(8) as pool:
            fut=[pool.submit(one,path,other) for path in paths]
            flags,removed=map(np.stack,zip(*(f.result() for f in fut)))
        with np.load(root/f'transfer-{p}.npz') as z:
            ref=z['flags']
        for j,i in ((0,1),(1,4)):
            np.testing.assert_array_equal(flags[...,j,0],ref[...,i])
        score=flags.sum(0)
        picks=np.random.default_rng(625+p).integers(len(flags),size=(10000,len(flags)))
        change=flags[:,1,0,:,1,:,1,None].astype(int)-flags[:,1,0,:,1,:,:][:,:,:,[0,2,3]]
        gain=change.sum(0)
        lo,hi=np.quantile(change[picks].sum(1),[.025,.975],axis=0)
        for j in (0,1):
            selected=score[...,j,1]
            ok[j]&=((selected>=.75*len(paths)).all() and (selected[0]-score[0,...,j,0]>=-2).all()
                    and (selected[0]-ref[...,0].sum(0)[0]>=-2).all() and (gain[:,j]>= [6,4,4]).all()
                    and (lo[:,j]>0).all())
            worst[j]=min(worst[j],selected.min()/len(paths))
        studies[p]=dict(verified=len(paths),attempted=64,complete=score.tolist(),removed=removed.sum(0).tolist(),
                        gains=gain.tolist(),lower=lo.tolist(),upper=hi.tolist())
    selected=int(max(np.flatnonzero(ok),key=lambda j:(worst[j],-j))) if ok.any() else None
    (root/'ranking.json').write_text(json.dumps(dict(qualified=ok.tolist(),selected=selected,banks=studies,
                 ordering=['no_filter','material_rank','distance_rank','random_rank'],movement=['frozen','new'],
                 removed_labels=['impossible','possible','unknown']),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    run(p.parse_args().root)
