"""Generate worked examples and outcome supervision for a three-operation selector."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import torch

from dense_motion.quantity_three_signs import DEMOS,physical_triple,PALETTES,movie,observe,frozen_operations

WORKED={
 'plus':[(2,1),(3,1),(5,1),(6,1),(7,1),(2,3),(3,2),(3,3),(2,4),(2,5),(4,3),(3,4)],
 'minus':[(2,1),(3,1),(5,1),(6,1),(7,1),(6,2),(7,2),(9,2),(5,3),(6,3),(7,3),(8,3)],
 'times':[(2,1),(3,1),(5,1),(1,2),(1,3),(1,4),(1,5),(2,3),(2,4),(2,5),(6,1),(1,6)]}
TRAIN_QUERIES=[(2,1),(3,1),(5,1)]
OPS=list(WORKED)


def outcome(op,a,b):
    if op=='plus':return a+b
    if op=='minus':return a-b
    return a*b


def layout(args):
    home,c,k=args;torch.set_num_threads(1)
    rng=np.random.default_rng([858,c,k]);ident=858000000+10000*c+k
    source=[];query=[];cards=np.full((2,10),-1)
    empty=np.full((128,128,3),PALETTES[c][0],dtype='u1')
    for n in range(1,11):
        try:clip=np.array(movie(rng,2,c,empty,remove_index=0)[1] if n==1 else movie(rng,n,c,empty))
        except ValueError:continue
        cards[:,n-1]=[observe(home,clip,empty,s) for s in (0,1)]
    for op in OPS:
        source.append([physical_triple(home,rng,c,op,a,b)[0] for a,b in WORKED[op]])
        query.append([physical_triple(home,rng,c,op,a,b)[0] for a,b in TRAIN_QUERIES])
    return ident,cards,source,query


def run(home):
    if not json.loads((home/'quantity-three-signs/decision.json').read_text())['qualified']:return
    root=home/'quantity-sign-selector';root.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(layout,[(home,c,k) for c in (0,2) for k in range(8)]))
    ids,cards,source,queries=map(np.array,zip(*rows))
    sm=np.array([[(a,b,outcome(op,a,b)) for a,b in WORKED[op]] for op in OPS])
    qm=np.array([[(a,b,outcome(op,a,b)) for a,b in TRAIN_QUERIES] for op in OPS])
    held={(a,b,outcome(op,a,b)) for op,a,b in DEMOS}
    assert not held.intersection(map(tuple,sm.reshape(-1,3))) and not held.intersection(map(tuple,qm.reshape(-1,3)))
    ds=(source==sm[None,:,:,None]).all(-1).mean(0);qs=(queries==qm[None,:,:,None]).all(-1).mean(0)
    cs=(cards==np.arange(1,11)).mean(0)
    passed=bool(min(ds.min(),qs.min(),cs.min())>=.75)
    np.savez_compressed(root/'physical.npz',ids=ids,cards=cards,worked=source,queries=queries)
    d=dict(qualified=passed,layouts=ids.tolist(),worked=WORKED,queries=TRAIN_QUERIES,worked_accuracy=ds.tolist(),query_accuracy=qs.tolist(),card_accuracy=cs.tolist())
    (root/'material.json').write_text(json.dumps(d,indent=2)+'\n')
    print('material',passed,ds.min(),qs.min(),cs.min(),flush=True)


@torch.inference_mode()
def package(home):
    import hashlib
    root=home/'quantity-sign-selector'
    if not json.loads((root/'material.json').read_text())['qualified']:return
    with np.load(root/'physical.npz') as z:ids,cards,worked,queries=[z[k] for k in ('ids','cards','worked','queries')]
    held={(a,b,outcome(op,a,b)) for op,a,b in DEMOS}
    cells=ids%1000000//10000;data={};coverage=[];rng=np.random.default_rng(858)
    for s in (0,1):
        ops=frozen_operations(home,s)
        x=[];y=[];qs=[];cal=[]
        for i in range(len(ids)):
            other=np.flatnonzero(cells!=cells[i])
            for m,examples in enumerate(worked[i,:,:,s]):
                for demo in examples:
                    if min(demo)<=0 or tuple(demo) in held or tuple(demo[:2]) in ((5,2),(4,1)):continue
                    for j in other:
                        qdeck=rng.choice(other[other!=j]);ldeck=rng.choice(np.flatnonzero((cells==cells[i])&(ids!=ids[i])))
                        for a,b,target in queries[j,m,:,s]:
                            if min(a,b,target)<=0 or (a,b,target) in held or (a,b) in ((5,2),(4,1)):continue
                            bound=[]
                            for val,deck in ((a,cards[ldeck,s]),(b,cards[qdeck,s])):
                                d=abs(deck-val);bound.append(deck[rng.choice(np.flatnonzero(d==d.min()))])
                            if tuple(bound) in ((5,2),(4,1)):continue
                            x.append(demo);qs.append(bound);y.append(target);cal.append(cards[j,s])
        qs=np.array(qs);pred=ops(np.array(cal),qs[:,0],qs[:,1])
        if not np.isfinite(pred).all():raise ValueError('a training primitive did not return a candidate')
        data[f'x{s}']=np.array(x,dtype='f');data[f'y{s}']=np.array(y,dtype='f')
        data[f'candidates{s}']=pred.astype('f');data[f'query{s}']=qs
        coverage.append(dict(rows=len(y),distinct_worked=len(np.unique(x,axis=0)),distinct_queries=len(np.unique(qs,axis=0))))
    dest=root/'upload';dest.mkdir(exist_ok=True)
    path=dest/'episodes.npz';np.savez_compressed(path,**data)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    Path(__file__).with_name('sign-episodes.sha256').write_text(digest+'\n')
    (root/'preflight.json').write_text(json.dumps(dict(qualified=True,rows=coverage,sha256=digest),indent=2)+'\n')
    print(coverage,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('--package',action='store_true');a=p.parse_args()
    (package if a.package else run)(a.home.resolve())
