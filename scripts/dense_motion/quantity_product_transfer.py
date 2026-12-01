"""Test either supplied repetition or two expression trees after the held-product decision."""
import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_product_fit import network
from dense_motion.quantity_product_source import run as make


def card_credit(outputs, options, answer, valid):
    distance = np.abs(outputs[...,None]-options)
    best = distance == distance.min(-1,keepdims=True)
    return valid*(best[...,answer-2]/best.sum(-1))


def addition(w,x,y):
    return w[0]*x+w[1]*y+w[2]


def repeat(w,a,b,once):
    value=b.astype(float)
    for step in range(1,2 if once else 10):
        value=np.where(a>step,addition(w,value,b),value)
    return value


def product(root,seed,arm):
    pack=torch.load(root/'results'/f'{seed}-{arm}.pt',weights_only=True,map_location='cpu')
    net=network().eval();net.load_state_dict(pack['weights'])
    def predict(a,b):
        x=torch.tensor(np.stack((a,b),axis=-1),dtype=torch.float32)
        return (net((x-pack['xm'])/pack['xs']).squeeze(-1)*pack['ys']+pack['ym']).numpy()
    return predict


@torch.inference_mode()
def run(home):
    passed=json.loads((home/'quantity-product-834/exam.json').read_text())['qualified']
    if passed:
        if not json.loads((home/'quantity-product-836/exam.json').read_text())['qualified']:return
        make(home,838)
    bank=838 if passed else 834
    dest=home/f'quantity-product-{bank}'
    with np.load(dest/'source.npz') as z:ids,all_decks=z['ids'],z['decks']
    # Card values are stored under the physical teaching movie they were bound to.
    cells=ids%1000000//10000
    with np.load(home/'quantity-binary-addition/results/binary.npz') as z:weights=z['weights']
    all_scores=[];readings=[]
    for seed in (0,1):
        w,shuffle=weights[seed]
        multiply=product(home/'quantity-product-head',seed,'observed')
        shuffled=product(home/'quantity-product-head',seed,'shuffled')
        decks=all_decks[:,seed]
        per_layout=[]
        for i,deck in enumerate(decks):
            candidates=np.flatnonzero(cells!=cells[i])
            roles=np.array([r for r in permutations(candidates,3 if passed else 2) if len(set(cells[list(r)]))==len(r)]).T
            n=len(roles[0]);valid=np.all(deck[1:]>0)
            if passed:
                j,k,l=roles;trials=[]
                for left,middle,right in ((2,3,2),(2,2,3)):
                    a,b,c=decks[j,left-1],decks[k,middle-1],decks[l,right-1]
                    mask=valid&(a>0)&(b>0)&(c>0)
                    u=addition(w,multiply(a,b),c);v=multiply(a,addition(w,b,c))
                    su=addition(w,shuffled(a,b),c);sv=shuffled(a,addition(w,b,c))
                    pairs=[(u,v),(u,u),(v,v),(su,sv),(a*b+c,a*(b+c))]
                    target=(left*middle+right,left*(middle+right))
                    trials.append([np.mean(card_credit(x,deck[1:],target[0],mask)*card_credit(y,deck[1:],target[1],mask)) for x,y in pairs])
                per_layout.append(trials)
            else:
                j,k=roles;hits=np.ones((3,n))
                for a,b in ((3,3),(3,2),(2,3)):
                    x,y=decks[j,a-1],decks[k,b-1];mask=valid&(x>0)&(y>0)
                    for m,(ww,once) in enumerate(((w,False),(w,True),(shuffle,False))):
                        hits[m]*=card_credit(repeat(ww,x,y,once),deck[1:],a*b,mask)
                per_layout.append(hits.mean(1))
        all_scores.append(per_layout)
        if not passed:readings.append([float(repeat(w,np.array(a),np.array(b),False)) for a,b in ((3,3),(3,2),(2,3))])
    scores=np.array(all_scores);means=scores.mean(1);per=scores.reshape((2,4,6)+scores.shape[2:]).mean(2)
    d=dict(mode='composition' if passed else 'supplied repetition',scores=means.tolist(),by_palette=per.tolist(),
           methods=['learned','always left','always right','shuffled product','supplied arithmetic'] if passed else ['supplied loop, learned add','only one addition','supplied loop, shuffled add'],
           unrounded=readings,layouts=ids.tolist())
    if passed:d['qualified']=bool(means[:,:,0].min()>=.75 and per[:,[1,3],:,0].min()>=.75 and means[:,:,-1].min()>=.75 and np.min(means[:,:,0]-means[:,:,1:4].max(-1))>=.25)
    (dest/'transfer.json').write_text(json.dumps(d,indent=2)+'\n');print(d['mode'],means,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);run(p.parse_args().home.resolve())
