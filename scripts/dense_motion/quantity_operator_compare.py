"""Test the improvement in a held four-to-three sign decision on shared trials."""
import argparse,json
from pathlib import Path
import numpy as np
from dense_motion.quantity_card_binding import balanced_weights
from dense_motion.quantity_operator_score import memories


def compare(root,panel,reference):
    home=root.parent
    with np.load(panel/'layout-scores.npz') as z,np.load(reference/'layout-scores.npz') as old:
        for key in ('layouts','event_ids','card_n'):np.testing.assert_array_equal(z[key],old[key])
        ids=z['layouts'];n=z['card_n'];valid=n>0
        diff=(z['card'][...,0]-old['card'][...,0])/np.maximum(n,1)[...,None,None]
    _,_,blocks,cells=memories(home)
    rng=np.random.default_rng(708)
    wl=balanced_weights(ids%1000000//10000,rng)
    wb=balanced_weights(np.array([cells[np.flatnonzero(blocks==i)[0]] for i in range(n.shape[1])]),rng)
    w=wl[:,:,None]*wb[:,None,:]*valid;w=w/w.sum((1,2),keepdims=True)
    point=diff.sum((0,1))/valid.sum()
    low,high=np.quantile(np.tensordot(w,diff,axes=((1,2),(0,1))),[.025,.975],axis=0)
    raw=json.loads((panel/'scores.json').read_text())
    tests=dict(behavior=raw['qualified'],departure_gain=bool((point[:,0]>=.20).all() and (low[:,0]>0).all()),
               other_retention=bool((point[:,1:]>=-.05).all()))
    (panel/'comparison.json').write_text(json.dumps(dict(qualified=all(tests.values()),checks=tests,
        gain=point.tolist(),lower=low.tolist(),upper=high.tolist()),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','panel','reference'):p.add_argument(k,type=Path)
    a=p.parse_args();compare(a.root.resolve(),a.panel,a.reference)
