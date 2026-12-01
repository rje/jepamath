"""Matched block and cylinder action films, with a new independent four-sign vocabulary."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from dense_motion.quantity_compose import score
from dense_motion.quantity_event_features import encode
from paired_emptying.film import make, Reject


def film(args):
    root, cell, k = args
    ident = 712000000 + 10000*cell+k
    n = 3+2*(k%2)
    for shape in ('cylinder','block'):
        dest = root.parent/f'quantity-compose-{shape}'/'films'/f'{ident}.npz'
        bad = dest.with_suffix('.rejected')
        if dest.exists() or bad.exists():
            continue
        try:
            data,_ = make(ident,cell,n,box_aspects=[1.6]*n if shape=='block' else None)
        except Reject as exc:
            bad.write_text(str(exc))
            continue
        tmp=dest.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**data)
        tmp.replace(dest)


def prepare_lessons(stocks, bank=714):
    rng=np.random.default_rng(bank)
    mem,labels,cells,assignments=[],[],[],[]
    for cell in range(4):
        for pair in range(4):
            ids=[bank*1000000+10000*cell+2*pair+i for i in (0,1)]
            sources=[]
            for ident in ids:
                with np.load(stocks/'vectors'/f'{ident}.npz') as z:
                    if not z['valid'].all():
                        return None, dict(qualified=False,missing_roles=int(ident))
                    sources.append(z['emb'])
            mean=np.mean(sources,axis=0)
            for rank in (0,1):
                card=rng.permutation(4)
                ordered=mean[[rank,2+rank,4+rank,4+rank],[1,1,1,2]]
                mem.append(ordered[np.argsort(card)])
                labels.append(card);cells.append(cell)
                assignments.append(dict(layouts=ids,rank=rank,cards_for_quantities=card.tolist()))
    mem,labels,cells=map(np.asarray,(mem,labels,cells))
    base=np.take_along_axis(mem,labels[:,:,None,None],axis=1)
    recovery=[]
    for q,c in zip(base,cells,strict=True):
        dist=((q[:,None,None]-mem[cells!=c][None])**2).sum(-1)
        best=dist==dist.min(2,keepdims=True)
        target=labels[cells!=c].T[:,:,None,None]
        hits=np.take_along_axis(best/best.sum(2,keepdims=True),target,axis=2)[:,:,0]
        recovery.append(hits.mean(1))
    rates=np.mean(recovery,axis=0)
    return (mem,labels,None,cells),dict(qualified=bool((rates>=.75).all()),rates=rates.tolist(),assignments=assignments)


def run(root):
    home=root.parent;stocks=home/'quantity-compose-lessons'
    banks=[home/f'quantity-compose-{shape}' for shape in ('cylinder','block')]
    for bank in banks:
        for folder in ('films','events'):
            (bank/folder).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(film,[(root,c,k) for c,k in np.ndindex(4,64)]))
    names=sorted(set.intersection(*[{p.name for p in (b/'films').glob('*.npz')} for b in banks]))
    ns=np.zeros((4,2),int)
    for name in names:
        ident=int(Path(name).stem)
        ns[(ident%1000000)//10000,ident%2]+=1
    passed=bool(ns.min()>=4 and ns.sum(0).min()>=32)
    (root/'admission.json').write_text(json.dumps(dict(qualified=passed,cells=ns.tolist(),accepted=names),indent=2)+'\n')
    if not passed:return
    for module,args in [('quantity_operator_stocks',[stocks,714,8]),('quantity_operator_targets',[stocks])]:
        subprocess.run([sys.executable,'-m','dense_motion.'+module,*map(str,args)],check=True)
    lessons,check=prepare_lessons(stocks)
    (root/'signs.json').write_text(json.dumps(check,indent=2)+'\n')
    if not check['qualified']:return
    for b in banks:
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(encode,[(b,b/'films'/name,3+2*(int(Path(name).stem)%2)) for name in names]))
        assert sorted(p.name for p in (b/'events').glob('*.npz'))==names
        score(home,b/'scores.json',b,lessons)
    x,y=[json.loads((b/'scores.json').read_text()) for b in banks]
    diff=np.array(y['scores'])[:,:,0]-np.array(x['scores'])[:,:,0]
    passed=bool(x['qualified'] and y['qualified'] and diff.min()>=-.10)
    (root/'comparison.json').write_text(json.dumps(dict(qualified=passed,block_minus_cylinder=diff.tolist()),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    run(args.root.resolve())
