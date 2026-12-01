"""Prepare a matched curriculum comparison with the double-addition exam pairs excluded."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.quantity_hidden_rule import WORKED, answers, calls
from dense_motion.quantity_rule_source import family
from dense_motion.quantity_three_signs import frozen_operations, one

ARMS=('neither','left','right','both')


def item(rng, program, row, valid, contexts):
    u,v = contexts[rng.integers(len(contexts))]
    if rng.integers(2):u,v=v,u
    q = rng.choice(valid[(valid!=u)&(valid!=v)])
    return program,[u,v,q],row[[u,v,q]]


@torch.inference_mode()
def stage(home):
    root=home/'quantity-rule-exposure'
    upload=root/'upload'
    upload.mkdir(parents=True,exist_ok=True)
    film=home/'quantity-sign-896'
    film.mkdir(exist_ok=True)
    cache=film/'material.npz'
    if not cache.exists():
        with ProcessPoolExecutor(4) as pool:
            rows=list(pool.map(one,[(home,c,k,896) for c in range(4) for k in range(4)]))
        ids,_,decks=map(np.array,zip(*rows))
        np.savez_compressed(cache,ids=ids,decks=decks)
    with np.load(cache) as z:
        ids,decks=z['ids'],z['decks']
    assert np.all(decks==np.arange(1,11))
    pairs,ordinary=family(5)
    targets=answers(*pairs.T).T
    all_rows=np.array([row for _,row,_,_ in ordinary]+list(targets))
    exam=json.loads((home/'quantity-hidden-rule/pilot.json').read_text())
    reserved=set(WORKED)|set(map(tuple,exam['queries']))
    target_defs=[]
    for r,row in enumerate(targets):
        valid=np.array([i for i,p in enumerate(pairs) if tuple(p) not in reserved and row[i]<=10])
        contexts=[(u,v) for u,v in itertools.combinations(valid,2)
                  if ((all_rows[:,u]==row[u])&(all_rows[:,v]==row[v])).sum()==1]
        assert len(contexts)==24 and set(map(tuple,pairs[valid])).isdisjoint(reserved)
        target_defs.append((r,row,valid,contexts))
    rng=np.random.default_rng(896)
    fixed=[item(rng,*spec) for spec in ordinary for _ in range(448)]
    controls=[item(rng,*spec) for spec in ordinary for _ in range(64)]
    extras=[[item(rng,*spec) for _ in range(768)] for spec in target_defs]
    augments=[controls,extras[0],extras[1],extras[0][:384]+extras[1][:384]]
    cells=ids%1000000//10000
    n=len(fixed)+len(controls)
    placements=np.array([[rng.choice(np.flatnonzero(cells==c)) for c in rng.permutation(4)] for _ in range(n)])
    payload={}
    rows=[]
    for arm,extra in zip(ARMS,augments):
        program,index,ends=(np.array(z) for z in zip(*(fixed+extra)))
        a,b=np.moveaxis(pairs[index],-1,0)
        query=pairs[index[:,-1]]
        payload[f'{arm}_query']=query
        accuracy=[]
        for s in (0,1):
            cal,left,right,out=[decks[ix,s] for ix in placements.T]
            ix=np.arange(n)[:,None]
            readings=np.stack([left[ix,a-1],right[ix,b-1],out[ix,ends-1]],-1)
            unique,inv=np.unique(np.column_stack([cal,readings[:,-1,:2]]),axis=0,return_inverse=True)
            cand=calls(frozen_operations(home,s),unique[:,:10],unique[:,10],unique[:,11])[inv.reshape(-1)]
            truth=readings[:,-1,2]
            accuracy.append(float(np.mean(abs(cand[np.arange(n),program]-truth)<.5)))
            payload.update({f'{arm}_worked{s}':readings[:,:2].astype('f'),f'{arm}_ending{s}':truth.astype('f'),f'{arm}_choices{s}':cand.astype('f')})
        counts=np.bincount(program,minlength=18)
        rows.append(dict(arm=arm,examples=n,left=int(counts[0]),right=int(counts[1]),executor_accuracy=accuracy))
    assert [(r['left'],r['right']) for r in rows]==[(0,0),(768,0),(0,768),(384,384)]
    for arm in ARMS[1:]:
        assert np.array_equal(payload['neither_worked0'][:len(fixed)],payload[f'{arm}_worked0'][:len(fixed)])
    path=upload/'exposure.npz';np.savez_compressed(path,**payload)
    d=dict(qualified=all(min(r['executor_accuracy'])>=.95 for r in rows),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
           layouts=ids.tolist(),shared_rows=len(fixed),arms=rows,excluded_operand_pairs=sorted(reserved))
    (root/'preflight.json').write_text(json.dumps(d,indent=2))
    print(json.dumps(d))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);stage(p.parse_args().home.resolve())
