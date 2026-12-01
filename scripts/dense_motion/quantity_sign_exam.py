"""Test whether unseen physical worked examples select the right independently grounded answers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import torch

from dense_motion.quantity_three_signs import SETS,QUERY,one,frozen_operations
from dense_motion.quantity_sign_fit import network
from dense_motion.quantity_sign_compare import ARMS,head,logits

METHODS=['learned','shuffled','outcome only','operands only','fixed addition','shifted glyph lookup','supplied selector','given meaning']


def winners(value):
    selected=(value==value.max(-1,keepdims=True)).astype(float)
    return selected/selected.sum(-1,keepdims=True)


def load_heads(root,seed):
    models=[]
    for arm in ('observed','shuffled'):
        net=network().eval();net.load_state_dict(torch.load(root/'results'/f'{seed}-{arm}.pt',map_location='cpu',weights_only=True))
        models.append(net)
    return models


def compare_heads(root,s,arm):
    models=[]
    for control in ('observed','shuffled'):
        model=head(arm).eval()
        model.load_state_dict(torch.load(root/'results'/f'{s}-{arm}-{control}.pt',weights_only=True,map_location='cpu'))
        models.append(model)
    return models


@torch.inference_mode()
def exam(home,bank,arm=None,rng_bank=None):
    root=home/'quantity-sign-selector'
    if bank==862 and not json.loads((home/'quantity-sign-860/decision.json').read_text())['qualified']:return
    if bank==866 and not json.loads((home/f'quantity-sign-864/{arm}.json').read_text())['qualified']:return
    dest=home/f'quantity-sign-{bank}';dest.mkdir(exist_ok=True)
    cache=dest/'material.npz'
    if cache.exists():
        with np.load(cache) as z:ids,obs,decks=[z[k] for k in ('ids','obs','decks')]
    else:
        with ProcessPoolExecutor(4) as pool:records=list(pool.map(one,[(home,c,k,bank) for c in range(4) for k in range(6)]))
        ids,obs,decks=map(np.array,zip(*records))
        np.savez_compressed(cache,ids=ids,obs=obs,decks=decks)
    cells=ids%1000000//10000;rng=np.random.default_rng(bank if rng_bank is None else rng_bank)
    all_joint=[];individual=[];traces=[]
    for s in (0,1):
        experts=frozen_operations(home,s)
        raw,shuf=load_heads(root,s) if arm is None else compare_heads(home/'quantity-sign-compare',s,arm)
        def scores(model,e,cards):
            raw_input=torch.tensor(e,dtype=torch.float32)
            if arm is None:return model(raw_input/5)
            predicted=experts(cards,e[:,0],e[:,1])
            return logits(model,arm,raw_input,torch.tensor(predicted,dtype=torch.float32))
        rows=[];singles=[]
        probe=obs[0,:,s];ref=np.repeat(decks[:1,s],len(probe),axis=0)
        traces.append(dict(worked=probe.tolist(),probabilities=scores(raw,probe,ref).softmax(-1).numpy().tolist()))
        for i in range(len(ids)):
            j,k,l=np.array([(j,k,l) for j in range(len(ids)) for k in range(len(ids)) for l in range(len(ids)) if len({cells[i],cells[j],cells[k],cells[l]})==4]).T
            cards=decks[l,s];perm=rng.random(cards.shape).argsort(1);options=np.take_along_axis(cards,perm,axis=1)
            board=[];board_single=[]
            for ds in SETS:
                demos=obs[i,ds,s]
                glyphs=rng.random((len(l),3)).argsort(1)
                attached=demos[glyphs.argsort(1)]
                route=[]
                for meaning in range(3):
                    e=attached[np.arange(len(l)),glyphs[:,meaning]]
                    err=abs(experts(cards,e[:,0],e[:,1])-e[:,2,None])
                    err=np.where(np.isfinite(err),err,np.inf)
                    cols=[winners(scores(net,e*mask,cards).numpy()) for net,mask in ((raw,1),(shuf,1),(raw,np.array([0,0,1])),(raw,np.array([1,1,0])))]
                    cols.append(winners(-err))
                    route.append(np.stack(cols,1)*np.all(e>0,axis=1)[:,None,None])
                questions=[];per_mean=[]
                for a,b in QUERY:
                    x,y=decks[j,s,a-1],decks[k,s,b-1];pred=experts(cards,x,y)
                    delta=abs(pred[:,:,None]-options[:,None])
                    near=(delta==delta.min(-1,keepdims=True)).astype(float);near/=np.maximum(1,near.sum(-1,keepdims=True))
                    valid=(x>0)&(y>0)&(cards>0).all(1)
                    meaning_scores=[]
                    for m,target in enumerate((a+b,a-b,a*b)):
                        h=(near*(perm[:,None]+1==target)).sum(-1)*valid[:,None]
                        v=(h[:,None,:]*route[m]).sum(-1)
                        meaning_scores.append(np.column_stack((v[:,:4],h[:,0],(h*route[(m+1)%3][:,0]).sum(1),v[:,4],h[:,m])))
                    sm=np.stack(meaning_scores);questions.append(sm.prod(0).mean(0));per_mean.append(sm.mean(1))
                board.append(questions);board_single.append(per_mean)
            rows.append(board);singles.append(board_single)
        all_joint.append(rows);individual.append(singles)
    h=np.array(all_joint);v=h.mean(1);p=h.reshape(2,4,6,2,2,len(METHODS)).mean(2)
    passed=bool(v[...,[0,6,7]].min()>=.75 and p[:,[1,3]][...,[0,6,7]].min()>=.75 and
                (v[...,0]-v[...,[1,4,5]].max(-1)).min()>=.25)
    d=dict(qualified=passed,methods=METHODS,queries=QUERY,contrasts=['same operands','same outcome'],joint=v.tolist(),
           by_palette=p.tolist(),individual=np.mean(individual,axis=1).tolist(),traces=traces,layouts=ids.tolist())
    np.savez_compressed(dest/(f'{arm}-scores.npz' if arm else 'scores.npz'),ids=ids,decks=decks,obs=obs,joint=h)
    (dest/(f'{arm}.json' if arm else 'decision.json')).write_text(json.dumps(d,indent=2)+'\n')
    print(bank,arm,passed,v[...,0],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('bank',type=int,choices=(860,862,864,866));a=p.parse_args()
    for arm in (ARMS if a.bank>=864 else (None,)):exam(a.home.resolve(),a.bank,arm)
