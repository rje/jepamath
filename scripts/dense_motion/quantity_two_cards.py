"""Compare two independent demonstrations with repeating one example of a quantity sign."""
import argparse
import json
from pathlib import Path

import numpy as np

from dense_motion.quantity_card_binding import CARDS, balanced_weights, credit, load


def run(root,demos=None,queries=None):
    root=root.resolve();admission=json.loads((root/'admission.json').read_text())
    if not all(v['adequate'] for v in admission.values()):return
    names,demo=load(demos or root.parent/'quantity-card-two-demos')
    ids,query=load(queries or root.parent/'quantity-card-two-queries')
    assert len(names)==32 and len(ids)==admission['queries']['layouts']
    assert np.all(names[::2]+1==names[1::2])
    dc=(names[::2]%1000000)//10000;qc=(ids%1000000)//10000
    matches=dc[:,None]!=qc[None,:]
    hit=np.zeros((16,len(ids),4,2,2,3,2))
    assignments=[]
    rng=np.random.default_rng(688)
    base=[rng.permutation(4) for _ in range(4)]
    for block in range(16):
        for order,rank in np.ndindex(2,2):
            first=block*2+order;second=block*2+1-order
            cards=np.roll(base[dc[block]],(block+2*order+rank)%4)
            assignments.append(dict(first=int(names[first]),second=int(names[second]),rank=rank,cards_for_quantities=[CARDS[x] for x in cards]))
            source=demo[first,rank::2,0]
            memories=np.stack([source,(source+demo[second,rank::2,0])/2],axis=-2)[np.argsort(cards)]
            for j in np.flatnonzero(matches[block]):
                for tr in (0,1):
                    candidate=query[j,tr::2,1]
                    # card, candidate, seed, visual head, demonstration condition
                    dist=((memories[:,None]-candidate[None,:,:,:,None,:])**2).sum(-1)
                    to_card=credit(dist,0);to_set=credit(dist,1)
                    for n,card in enumerate(cards):
                        hit[block,j,n,:,0]+=to_card[card,n]/8
                        hit[block,j,n,:,1]+=to_set[card,n]/8
    for c in range(4):
        tags=np.array([row['cards_for_quantities'] for row in assignments if (row['first']%1000000)//10000==c])
        for name in CARDS:np.testing.assert_array_equal((tags==name).sum(0),np.full(4,4))
    point=hit.sum((0,1))/matches.sum()
    wd,wq=balanced_weights(dc,rng),balanced_weights(qc,rng)
    w=wd[:,:,None]*wq[:,None,:]*matches;w=w/w.sum((1,2),keepdims=True)
    sample=np.tensordot(w,hit,axes=((1,2),(0,1)))
    low,high=np.quantile(sample,[.025,.975],axis=0)
    gain=point[...,2,1]-point[...,2,0]
    gci=np.quantile(sample[...,2,1]-sample[...,2,0],[.025,.975],axis=0)
    result=dict(qualified=bool((point[...,2,1]>=.80).all() and (low[...,2,1]>=.75).all()),
        causal=bool(gain[3,1,1]>=.05 and gci[0,3,1,1]>0 and (gain>=-.02).all()),scores=point.tolist(),lower=low.tolist(),upper=high.tolist(),
        gains=gain.tolist(),gain_interval=gci.tolist(),demo_blocks=16,demo_layouts=len(names),test_layouts=len(ids),lessons=len(assignments),
        trials_per_direction=int(matches.sum()*32),axes='quantity, seed, direction (to card, to inventory), head (before pairing, shuffled, paired), example (repeat, independent)')
    (root/'assignments.json').write_text(json.dumps(assignments,indent=2)+'\n')
    (root/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--demos',type=Path);p.add_argument('--queries',type=Path);run(**vars(p.parse_args()))
