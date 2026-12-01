"""Check identifiability and executability of two held two-step arithmetic rules."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_three_signs import frozen_operations

PROGRAMS = list(itertools.product(range(3),range(3),range(2)))
WORKED = [(1,2),(2,1)]


def answers(a,b):
    return np.stack((a+b+a,a+b+b),-1)


def exact(cal,a,b):
    return np.stack((a+b,a-b,a*b),-1)


def calls(calc,cal,a,b):
    first = calc(cal,a,b)
    result = []
    for inner,outer,which in PROGRAMS:
        val = first[:,inner]
        dist = abs(cal-val[:,None])
        best = (dist == dist.min(1,keepdims=True))
        valid = (best.sum(1)==1) & (val>=.5) & (val<=10.5)
        intermediate = cal[np.arange(len(cal)),best.argmax(1)]
        read = calc(cal,intermediate,(a,b)[which])[:,outer]
        result.append(np.where(valid & (read>=.5) & (read<=10.5),read,np.nan))
    return np.stack(result,-1)


@torch.inference_mode()
def run(home):
    dest = home/'quantity-hidden-rule'
    dest.mkdir(exist_ok=True)
    with np.load(home/'quantity-sign-886/material.npz') as z:
        decks,ids = z['decks'],z['ids']
    cells = ids%1000000//10000
    queries = [(a,b) for a,b in itertools.product(range(1,11),repeat=2)
               if a!=b and (a,b) not in WORKED and max(answers(a,b))<=10
               and not {a+b,a-b,a*b}.intersection(answers(a,b))]
    rows = []
    for s in (0,1):
        for kind,fn in [('exact',exact),('frozen',frozen_operations(home,s))]:
            # Cross 24 deterministic quartets of distinct cameras. The banks have
            # independently filmed cards. Candidate search never sees a query answer.
            rng = np.random.default_rng(890)
            indices = [[i,*[rng.choice(np.flatnonzero(cells==z)) for z in rng.permutation([c for c in range(4) if c!=cell])]]
                       for i,cell in enumerate(cells)]
            cal,left,right,out = [decks[k,s] for k in np.array(indices).T]
            errors = np.zeros((len(ids),2,len(PROGRAMS)))
            for a,b in WORKED:
                preds = calls(fn,cal,left[:,a-1],right[:,b-1])
                endings = out[:,answers(a,b)-1]
                errors += (endings[:,:,None]-preds[:,None,:])**2
            errors = np.where(np.isfinite(errors),errors,np.inf)
            best = (errors==errors.min(-1,keepdims=True)) & np.isfinite(errors)
            weight = best/np.maximum(1,best.sum(-1,keepdims=True))
            joint = []
            single = []
            primitives = []
            for a,b in queries:
                x,y = left[:,a-1],right[:,b-1]
                value = calls(fn,cal,x,y)
                dist = abs(value[:,:,None]-out[:,None,:])
                win = (dist==dist.min(-1,keepdims=True)).astype(float)
                win /= np.maximum(1,win.sum(-1,keepdims=True))
                correct = win[:,:,answers(a,b)-1].transpose(0,2,1)
                hit = (weight*correct).sum(-1)
                joint.append(hit.prod(1).mean())
                single.append(hit.mean(0).tolist())
                base = fn(cal,x,y)
                sep = abs(base[:,:,None]-out[:,None,:])
                ties = (sep==sep.min(-1,keepdims=True)).astype(float)
                ties /= np.maximum(1,ties.sum(-1,keepdims=True))
                primitives.append(ties[:,:,answers(a,b)-1].max(1).mean(0).tolist())
            rows.append(dict(seed=s,kind=kind,joint=joint,by_rule=single,best_single_primitive=primitives,
                             selected_programs=np.flatnonzero(best.any((0,1))).tolist(),
                             ties=best.sum(-1).max(0).tolist(),first_layout=best[0].tolist()))
    d=dict(qualified=all(min(r['joint'])>=.75 for r in rows),queries=queries,worked=WORKED,programs=PROGRAMS,rows=rows,layouts=ids.tolist())
    (dest/'pilot.json').write_text(json.dumps(d,indent=2))
    print(queries,[(r['kind'],r['seed'],min(r['joint']),r['ties']) for r in rows])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('home',type=Path)
    run(p.parse_args().home.resolve())
