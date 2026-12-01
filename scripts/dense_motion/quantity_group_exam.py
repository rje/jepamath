"""Require exact partitions in both alternative movies with a matched number of pieces."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from dense_motion.quantity_density_exam import load_model
from dense_motion.quantity_equal_groups import materials
from dense_motion.quantity_group_fit import network,logits
from dense_motion.quantity_group_lessons import tracks_from_maps


@lru_cache(None)
def reader(root,seed,arm):
    net=network().eval()
    net.load_state_dict(torch.load(root/'results'/f'{seed}-{arm}.pt',map_location='cpu',weights_only=True))
    return net


def partition(root,tracks,seed,method):
    if tracks is None or not len(tracks):return None
    rel=tracks-tracks[:,:1]
    i,j=np.triu_indices(len(rel),1)
    if method=='displacement':
        edges=cdist(rel[:,2],rel[:,2])<=2.5
    elif method=='copy total':
        return np.arange(len(tracks))
    else:
        if method=='still':rel=np.zeros_like(rel)
        net=reader(root,seed,'observed' if method in ('observed','still') else 'shuffled')
        inp=torch.tensor(np.stack([rel[i],rel[j]],axis=1),dtype=torch.float32)
        pair=logits(net,inp).numpy()>=0;edges=np.eye(len(tracks),dtype=bool)
        edges[i,j]=pair;edges[j,i]=pair
    return connected_components(edges,directed=False)[1]


def make_one(args):
    dest,bank,c,k=args;ident=bank*1000000+10000*c+k
    rng=np.random.default_rng([bank,c,k]);blocks={}
    for n in (6,8):
        result=materials(rng,n,c)
        if result is None:return None
        blocks[f'movie{n}'],blocks[f'truth{n}'],blocks[f'positions{n}'],blocks['empty']=result
    np.savez_compressed(dest/f'{ident}.npz',**blocks)
    return ident


METHODS=('observed','shuffled','still','displacement','copy total')


@torch.inference_mode()
def assess(args):
    root,dest,ident,refine=args;torch.set_num_threads(1);hits=np.zeros((2,2,2,len(METHODS)),bool);picked=[]
    with np.load(dest/f'{ident}.npz') as data:
        for t,n in enumerate((6,8)):
            clips,truth,pos=[data[f'{k}{n}'] for k in ('movie','truth','positions')]
            x=abs(clips.astype('i2')-data['empty']).max(-1).clip(0,48).astype('f')/48
            for seed in (0,1):
                heat=load_model(root.parent/'quantity-context-density','context',seed)(torch.tensor(x.reshape(-1,1,128,128))).square()[:,0].numpy().reshape(2,5,128,128)
                for arm,frames in enumerate(heat):
                    for m,method in enumerate(METHODS):
                        paths=tracks_from_maps(np.repeat(frames[:1],5,axis=0) if method=='still' else frames,refine=refine)
                        pred=partition(root,paths,seed,method)
                        if method=='observed':
                            picked.append(dict(total=n,seed=seed,arrangement=arm,predicted=[] if pred is None else np.bincount(pred).tolist()))
                        if pred is None or len(pred)!=n:continue
                        cost=cdist(paths[:,0],pos);a,b=linear_sum_assignment(cost);target=truth[arm,b]
                        hits[t,seed,arm,m]=cost[a,b].max()<=3 and np.array_equal(pred[:,None]==pred,target[:,None]==target)
    return hits,picked


def exam(home,bank,refine=False):
    root=home/'quantity-group-lessons';study=home/'quantity-group-refined' if refine else root
    dest=study/('development' if bank==804 else 'independent')
    scenes=dest/'movies';scenes.mkdir(parents=True,exist_ok=True);selected=[]
    with ProcessPoolExecutor(4) as pool:
        all_ids=list(pool.map(make_one,[(scenes,bank,c,k) for c in range(4) for k in range(12)]))
        for c in range(4):selected.extend([i for i in all_ids[12*c:12*c+12] if i is not None][:6])
        if len(selected)!=24:
            (dest/'decision.json').write_text(json.dumps(dict(qualified=False,reason='insufficient physical layouts'))+'\n');return False
        results=list(pool.map(assess,[(root,scenes,i,refine) for i in selected]))
    hits=np.stack([v for v,_ in results]);both=hits.all(axis=3);joint=both.mean(0)
    cells=both.reshape(4,6,2,2,len(METHODS)).mean(1)
    good=bool((joint[...,0]>=.75).all() and (cells[[1,3],...,0]>=.75).all() and (joint[...,0]-joint[...,1]>=.25).all())
    comparisons=None
    if refine:
        if bank==804:
            original=json.loads((root/'development/decision.json').read_text())
            assert original['layouts']==selected
            old=np.array(original['joint'])[...,0]
        else:
            with ProcessPoolExecutor(4) as pool:
                prior=list(pool.map(assess,[(root,scenes,i,False) for i in selected]))
            old=np.stack([v for v,_ in prior]).all(axis=3).mean(0)[...,0]
        comparisons=np.rint((joint[...,0]-old)*len(selected)).astype(int)
        if bank==804:good=good and bool((comparisons[0]>=0).all() and (comparisons[1]>=[2,1]).all())
    d=dict(qualified=good,additional_correct=None if comparisons is None else comparisons.tolist(),layouts=selected,methods=METHODS,axes='total six/eight, seed, method',joint=joint.tolist(),
           by_palette=cells.tolist(),by_arrangement=hits.mean(0).tolist(),predictions=[p for _,p in results])
    (dest/'decision.json').write_text(json.dumps(d,indent=2)+'\n')
    np.savez_compressed(dest/'layout-scores.npz',hits=hits,ids=selected)
    print(bank,good,joint[...,0],flush=True)
    return good


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('--refine',action='store_true');a=p.parse_args()
    if exam(a.home.resolve(),804,a.refine):exam(a.home.resolve(),810 if a.refine else 806,a.refine)
