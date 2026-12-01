"""Evaluate an archived physical demonstration on a disjoint, sign-grounded starting stock."""
import argparse,json
from pathlib import Path
import numpy as np
from dense_motion.quantity_card_binding import balanced_weights,credit,load


def run(root):
    root=root.resolve();home=root.parent
    ids,d=load(home/'quantity-sign-held-demos');test,q=load(home/'quantity-sign-held-queries')
    study=home/'quantity-sign-confirmation';lessons=json.loads((study/'assignments.json').read_text())
    assert json.loads((study/'analogy/results.json').read_text())['qualified']
    dc=(ids[::2]%1000000)//10000;qc=(test%1000000)//10000
    active=dc[:,None]!=qc[None,:];rng=np.random.default_rng(696)
    banks={3:[],5:[]}
    for p in sorted((root/'events').glob('*.npz')):
        with np.load(p) as z:banks[int(z['n'])].append((int(p.stem),z['states']))
    assert len(lessons)==len(banks[3])==len(banks[5])==64
    assignments={n:rng.permutation(len(banks[n])) for n in (3,5)}
    hit=np.zeros((16,len(q),2,2,3,3));joint=np.zeros((16,len(q),2,2,3));pairs=[]
    for l,lesson in enumerate(lessons):
        ia,ib=[int(np.flatnonzero(ids==lesson[k])[0]) for k in ('first','second')]
        block=ia//2;rank=lesson['rank']
        memory=(d[ia,rank::2,0]+d[ib,rank::2,0])/2
        for ix,n in enumerate((3,4)):
            demo_n=5 if n==3 else 3
            event_id,e=banks[demo_n][assignments[demo_n][l]]
            pairs.append(dict(lesson=l,event=event_id,starting_sign=lesson['cards_for_quantities'][n-2]))
            source=memory[n-2]
            for j in np.flatnonzero(active[block]):
                for tr in (0,1):
                    options=q[j,tr::2,1]
                    ans=[]
                    for op in (-1,0,1):
                        rev=int(op==1);change=e[rev,1]-e[rev,0] if op else 0.
                        scores=credit(((options-(source+change))**2).sum(-1),0)[n+op-2]
                        hit[block,j,ix,:,op+1]+=scores/8
                        if op:ans.append(scores)
                    joint[block,j,ix]+=ans[0]*ans[1]/8
    wd,wq=balanced_weights(dc,rng),balanced_weights(qc,rng)
    weights=wd[:,:,None]*wq[:,None,:]*active;weights=weights/weights.sum((1,2),keepdims=True)
    def stats(v):
        return v.sum((0,1))/active.sum(),np.quantile(np.tensordot(weights,v,axes=((1,2),(0,1))),[.025,.975],axis=0)
    rate,ci=stats(hit);both,bc=stats(joint)
    checks=dict(unchanged=bool((rate[:,:,1,2]>=.8).all()),changed=bool((rate[:,:,[0,2],2]>=.75).all()),both=bool((both[...,2]>=.65).all()))
    (root/'results.json').write_text(json.dumps(dict(qualified=all(checks.values()),checks=checks,scores=rate.tolist(),interval=ci.tolist(),
        joint=both.tolist(),joint_interval=bc.tolist(),film_count=128,tests=len(q),axes='starting quantity (3,4), seed, effect (departure, unchanged, reversed departure), head (before pairing, shuffled, paired)'),indent=2)+'\n')
    (root/'assignments.json').write_text(json.dumps(pairs,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
