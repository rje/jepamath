"""Use two freshly bound operation glyphs and carry the intermediate answer as a card."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path
import json
import numpy as np
import torch
from dense_motion.quantity_three_signs import SETS,one,frozen_operations
from dense_motion.quantity_sign_compare import ARMS,logits
from dense_motion.quantity_sign_exam import winners,compare_heads

ASSIGN=list(permutations(range(3),2))
METHODS=['learned','shifted lookup','ignore second glyph','always left tree','given meanings','supplied selector']


def card_distribution(candidate,routing,options):
    diff=abs(candidate[:,:,None]-options[:,None])
    best=(diff==diff.min(-1,keepdims=True)).astype(float)
    best/=np.maximum(1,best.sum(-1,keepdims=True))
    return (best*routing[:,:,None]).sum(1)


@torch.inference_mode()
def run(home):
    arm=None
    for name in ('shared-risk','shared-likelihood','raw-likelihood'):
        p=home/f'quantity-sign-866/{name}.json'
        if p.exists() and json.loads(p.read_text())['qualified']:arm=name;break
    if arm is None:return
    dest=home/'quantity-sign-868';dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:records=list(pool.map(one,[(home,c,k,868) for c in range(4) for k in range(6)]))
    ids,obs,decks=map(np.array,zip(*records));cells=ids%1000000//10000;rng=np.random.default_rng(868)
    joint=[];all_single=[];trace=[]
    for s in (0,1):
        net,_=compare_heads(home/'quantity-sign-compare',s,arm);predict=frozen_operations(home,s)
        layouts=[];layout_single=[]
        for i in range(len(ids)):
            leaf,inter,ans=np.array([(l,m,n) for l in range(len(ids)) for m in range(len(ids)) for n in range(len(ids)) if len({cells[i],cells[l],cells[m],cells[n]})==4]).T
            leaves=decks[leaf,s];calib=decks[ans,s]
            p1=rng.random(leaves.shape).argsort(1);p2=rng.random(leaves.shape).argsort(1)
            intermediate=np.take_along_axis(decks[inter,s],p1,axis=1);answers=np.take_along_axis(calib,p2,axis=1)
            valid=(leaves>0).all(1)&(intermediate>0).all(1)&(answers>0).all(1)
            # Cache arithmetic predictions for shared leaves and retrieved intermediate card values.
            cache={}
            def evaluate(a,b):
                key=(a.tobytes(),b.tobytes())
                if key not in cache:cache[key]=predict(calib,a,b)
                return cache[key]
            board=[];by_single=[]
            for ds in SETS:
                glyphs=rng.random((len(leaf),3)).argsort(1)
                attached=obs[i,ds,s][glyphs.argsort(1)]
                model=[];sup=[];given=[]
                for op in range(3):
                    e=attached[np.arange(len(leaf)),glyphs[:,op]]
                    cand=evaluate(e[:,0],e[:,1]);ok=(e>0).all(1)[:,None]
                    log=logits(net,arm,torch.tensor(e,dtype=torch.float32),torch.tensor(cand,dtype=torch.float32))
                    model.append(winners(log.numpy())*ok)
                    err=abs(cand-e[:,2,None]);sup.append(winners(-np.where(np.isfinite(err),err,np.inf))*ok)
                    given.append(np.broadcast_to(np.eye(3)[op],(len(leaf),3)))
                def solve(q,m,n,target,right,method,record=False):
                    r1,r2=model[m],model[n]
                    if method==1:r1,r2=model[(m+1)%3],model[(n+1)%3]
                    elif method==2:r2=r1
                    elif method==3:right=False
                    elif method==4:r1,r2=given[m],given[n]
                    elif method==5:r1,r2=sup[m],sup[n]
                    a,b,c=(leaves[:,v-1] for v in q)
                    fist=card_distribution(evaluate(b,c) if right else evaluate(a,b),r2 if right else r1,intermediate)
                    chosen=np.zeros(len(leaf));last=np.zeros((len(leaf),10)) if record else None
                    for slot in np.flatnonzero(fist.any(0)):
                        code=intermediate[:,slot]
                        h=card_distribution(evaluate(a,code) if right else evaluate(code,c),r1 if right else r2,answers)
                        chosen+=fist[:,slot]*(h*(p2+1==target)).sum(1)
                        if record:last+=fist[:,slot,None]*h
                    if record:
                        trace.append(dict(seed=s,glyphs=glyphs[0].tolist(),operations=[m,n],right=right,leaves=q,
                                          intermediate=int(p1[0,fist[0].argmax()]+1) if fist[0].sum() else None,
                                          chosen=int(p2[0,last[0].argmax()]+1) if last[0].sum() else None,target=target))
                    return chosen*valid
                specs=[[(4,2,1),m,n,target,False] for (m,n),target in zip(ASSIGN,(5,6,3,2,9,7))]
                specs.extend([[(3,2,1),2,0,7,False],[(3,2,1),2,0,9,True],[(3,2,1),2,1,5,False],[(3,2,1),2,1,3,True]])
                items=np.array([[solve(*spec,method,record=i==0 and method==0) for method in range(6)] for spec in specs])
                board.append([items[a:b].prod(0).mean(1) for a,b in ((0,6),(6,8),(8,10))]);by_single.append(items.mean(-1))
            layouts.append(board);layout_single.append(by_single)
        joint.append(layouts);all_single.append(layout_single)
    h=np.array(joint);v=h.mean(1);p=h.reshape(2,4,6,2,3,6).mean(2)
    ctrl=np.stack((v[:,:,0,2],v[:,:,1,3],v[:,:,2,3]),axis=2)
    passed=bool(v[...,[0,4,5]].min()>=.75 and p[:,[1,3]][...,[0,4,5]].min()>=.75 and (v[...,0]-np.maximum(v[...,1],ctrl)).min()>=.25)
    d=dict(qualified=passed,selector=arm,methods=METHODS,contrasts=['all six sign assignments','two trees with addition','two trees with subtraction'],joint=v.tolist(),by_palette=p.tolist(),
           individual=np.mean(all_single,axis=1).tolist(),assignment_order=ASSIGN,examples=trace,layouts=ids.tolist())
    np.savez_compressed(dest/'scores.npz',ids=ids,decks=decks,obs=obs,joint=h)
    (dest/'decision.json').write_text(json.dumps(d,indent=2)+'\n');print('composition',passed,v[...,0],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);run(p.parse_args().home.resolve())
