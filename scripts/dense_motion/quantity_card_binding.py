"""Test a four-card association memory with one visual quantity demonstration per card."""
import argparse
import json
from pathlib import Path

import numpy as np

CARDS=('arch','cross','diamond','wave')


def load(folder):
    paths=sorted((folder/'pairing-replay').glob('*.npz'))
    features=[]
    for p in paths:
        with np.load(p) as z:
            features.append(z['emb'][:,:,:,1])  # Group memberships from the frozen five-frame reader.
    return np.array([int(p.stem) for p in paths]),np.stack(features)


def credit(distances,axis):
    winners=distances==distances.min(axis=axis,keepdims=True)
    return winners/winners.sum(axis=axis,keepdims=True)


def balanced_weights(cells,rng):
    weights=np.zeros((5000,len(cells)),int)
    for c in range(4):
        ix=np.flatnonzero(cells==c)
        weights[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=5000)
    return weights


def run(root):
    root=root.resolve()
    admission=json.loads((root/'admission.json').read_text())
    assert all(v['adequate'] for v in admission.values())
    demo,d=load(root.parent/'quantity-card-demos');query,q=load(root.parent/'quantity-card-queries')
    assert len(demo)==admission['demos']['layouts'] and len(query)==admission['queries']['layouts']
    dc=(demo%1000000)//10000;qc=(query%1000000)//10000
    rng=np.random.default_rng(684)
    perms=[rng.permutation(4) for _ in range(4)]
    active=dc[:,None]!=qc[None,:]
    hit=np.zeros((len(demo),len(query),4,2,2,3))
    fixed=np.zeros((len(demo),len(query),4))
    lessons=[]
    illustrative=None
    for i in range(len(demo)):
        rank=demo[i]%10000
        for pick in (0,1):
            # card_ids[n] is the demonstrated card for physical quantity n + 2.
            card_ids=np.roll(perms[dc[i]],int(2*rank+pick)%4)
            lesson=d[i,pick::2,0]
            memory=lesson[np.argsort(card_ids)]
            lessons.append(dict(layout=int(demo[i]),stock_rank=pick,cards_for_quantities=[CARDS[v] for v in card_ids]))
            for j in np.flatnonzero(active[i]):
                fixed[i,j]+=(card_ids==np.arange(4))*.5
                for group in (0,1):
                    tests=q[j,group::2,1]
                    distances=((memory[:,None]-tests[None,:])**2).sum(-1)
                    sign_answer=credit(distances,0)
                    stock_answer=credit(distances,1)
                    for n,card in enumerate(card_ids):
                        hit[i,j,n,:,0,:]+=sign_answer[card,n]*.25
                        hit[i,j,n,:,1,:]+=stock_answer[card,n]*.25
                    if illustrative is None:
                        illustrative=dict(lesson=lessons[-1],query_layout=int(query[j]),query_stock_rank=group,
                            correct_cards=[CARDS[v] for v in card_ids],
                            inferred_cards=[[CARDS[v] for v in distances[:,:,s,2].argmin(0)] for s in (0,1)],
                            inferred_choices=[[int(distances[card,:,s,2].argmin()+2) for card in card_ids] for s in (0,1)])
    for c in range(4):
        labels=np.array([v['cards_for_quantities'] for v in lessons if (v['layout']%1000000)//10000==c])
        assert all((labels==card).sum(0).tolist()==[2]*4 for card in CARDS)
    point=hit.sum((0,1))/active.sum()
    wd,wq=balanced_weights(dc,rng),balanced_weights(qc,rng)
    weights=wd[:,:,None]*wq[:,None,:]*active
    weights=weights/weights.sum((1,2),keepdims=True)
    sample=np.tensordot(weights,hit,axes=((1,2),(0,1)))
    lo,hi=np.quantile(sample,[.025,.975],axis=0)
    fair=(fixed.sum((0,1))/active.sum()).tolist()
    report=dict(qualified=bool((point[...,2]>=.80).all() and (lo[...,2]>=.75).all()),axes='quantity, detector seed, direction (inventory to card, card to inventory), head (before pairing, shuffled, paired)',
        demo_layouts=len(demo),test_layouts=len(query),lessons=len(lessons),scores=point.tolist(),lower=lo.tolist(),upper=hi.tolist(),
        trial_count_per_direction=int(active.sum()*16),fixed_mapping=fair,
        gain_over_shuffled=(point[...,2]-point[...,1]).tolist(),
        gain_interval=np.quantile(sample[...,2]-sample[...,1],[.025,.975],axis=0).tolist())
    (root/'bindings.json').write_text(json.dumps(lessons,indent=2)+'\n')
    (root/'example.json').write_text(json.dumps(illustrative,indent=2)+'\n')
    (root/'results.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
