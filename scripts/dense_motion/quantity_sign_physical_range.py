"""Test all unseen numerical cases as independently filmed physical demonstrations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import torch
from dense_motion.quantity_sign_compare import logits
from dense_motion.quantity_sign_coverage import cases
from dense_motion.quantity_sign_exam import compare_heads,winners
from dense_motion.quantity_sign_source import OPS
from dense_motion.quantity_three_signs import QUERY,PALETTES,movie,observe,physical_triple,frozen_operations


def make(args):
    home,c,k,items=args;rng=np.random.default_rng([870,c,k]);torch.set_num_threads(1)
    ident=870000000+c*10000+k
    empty=np.full((128,128,3),PALETTES[c][0],dtype='u1')
    cards=np.full((2,10),-1);data=[]
    for n in range(1,11):
        try:clip=np.array(movie(rng,2,c,empty,remove_index=0)[1] if n==1 else movie(rng,n,c,empty))
        except ValueError:continue
        cards[:,n-1]=[observe(home,clip,empty,s) for s in (0,1)]
    for (a,b,_),m in items:
        observed,_=physical_triple(home,rng,c,OPS[m],a,b)
        data.append(observed)
    return ident,data,cards


@torch.inference_mode()
def run(home):
    arm=None
    for a in ('shared-risk','shared-likelihood','raw-likelihood'):
        path=home/f'quantity-sign-866/{a}.json'
        if path.exists() and json.loads(path.read_text())['qualified']:arm=a;break
    if arm is None:return
    dest=home/'quantity-sign-870';dest.mkdir(exist_ok=True);items=cases(home)
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(make,[(home,c,k,items) for c in range(4) for k in range(6)]))
    ids,obs,decks=map(np.array,zip(*rows));cells=ids%1000000//10000;rng=np.random.default_rng(870)
    triples=np.array([v for v,_ in items]);meanings=np.array([m for _,m in items]);results=[];timeouts=[];meaning_scores=[]
    for s in (0,1):
        model,_=compare_heads(home/'quantity-sign-compare',s,arm);expert=frozen_operations(home,s)
        h=[];unavailable=[];sel=[]
        for i in range(len(ids)):
            j,k,l=np.array([(j,k,l) for j in range(len(ids)) for k in range(len(ids)) for l in range(len(ids)) if len({cells[i],cells[j],cells[k],cells[l]})==4]).T
            cal=decks[l,s];perm=rng.random(cal.shape).argsort(1);options=np.take_along_axis(cal,perm,axis=1)
            answer=[]
            for a,b in QUERY:
                x,y=decks[j,s,a-1],decks[k,s,b-1];pred=expert(cal,x,y)
                d=abs(pred[:,:,None]-options[:,None]);best=(d==d.min(-1,keepdims=True)).astype(float);best/=np.maximum(1,best.sum(-1,keepdims=True))
                hit=np.array([(best*(perm[:,None]+1==v)).sum(-1) for v in (a+b,a-b,a*b)])
                answer.append(hit*((x>0)&(y>0)&(cal>0).all(1))[None,:,None])
            scores=[];bad=[];selected=[]
            for t,m in enumerate(meanings):
                e=np.tile(obs[i,t,s],(len(l),1));pred=expert(cal,e[:,0],e[:,1])
                score=logits(model,arm,torch.tensor(e,dtype=torch.float32),torch.tensor(pred,dtype=torch.float32))
                err=abs(pred-e[:,2,None]);err=np.where(np.isfinite(err),err,np.inf)
                masks=[winners(score.numpy()),winners(-err),np.broadcast_to(np.eye(3)[m],pred.shape)]
                ok=(e>0).all(1)
                scores.append([np.mean(np.prod([(out[m]*masks[u]).sum(-1) for out in answer],0)*(ok if u<2 else 1)) for u in range(3)])
                selected.append((masks[0][:,m]*ok).mean());bad.append((~np.isfinite(pred[:,m])).mean())
            h.append(scores);unavailable.append(bad);sel.append(selected)
        results.append(h);timeouts.append(unavailable);meaning_scores.append(sel)
    h=np.array(results);v=h.mean(1)
    by=np.stack([v[:,meanings==m].mean(1) for m in range(3)],1)
    exact=(obs==triples[None,:,None,:]).all(-1).mean(0).T
    d=dict(arm=arm,methods=['learned','supplied selector','given meaning'],counts=np.bincount(meanings).tolist(),questions=QUERY,
           by_operation=by.tolist(),macro=by.mean(1).tolist(),triples=triples.tolist(),expected=meanings.tolist(),per_fact=v.tolist(),
           correct_meaning=np.mean(meaning_scores,1).tolist(),physical_exact=exact.tolist(),own_candidate_timeout=np.mean(timeouts,1).tolist(),layouts=ids.tolist())
    np.savez_compressed(dest/'scores.npz',joint=h,obs=obs,ids=ids,decks=decks)
    (dest/'audit.json').write_text(json.dumps(d,indent=2)+'\n');print('physical range',by[:,:,0],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);run(p.parse_args().home.resolve())
