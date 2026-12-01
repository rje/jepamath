"""Construct physically read training examples, excluding both target rule functions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.quantity_hidden_rule import PROGRAMS, answers, calls
from dense_motion.quantity_three_signs import frozen_operations, one


def arithmetic(op, a, b):
    return (a+b, a-b, a*b)[op]


def family(max_input=10):
    pairs = np.array(list(itertools.product(range(1,max_input+1),repeat=2)))
    a,b = pairs.T
    target = answers(a,b).T
    all_values, eligible = [], []
    for p,(first,second,reuse) in enumerate(PROGRAMS):
        mid = arithmetic(first,a,b)
        out = arithmetic(second,mid,(a,b)[reuse])
        if any(np.array_equal(out,ref) for ref in (*target,a,b)) or not np.any(out>0):
            continue
        valid = (mid>0)&(mid<=10)&(out>0)&(out<=10)
        all_values.append(np.where(valid,out,-1))
        eligible.append(p)
    values = np.stack(all_values)
    contexts = []
    for i,row in enumerate(values):
        ix = np.flatnonzero(row>0)
        fits = [(u,v) for u,v in itertools.combinations(ix,2)
                if np.count_nonzero((values[:,u]==row[u]) & (values[:,v]==row[v])) == 1]
        if len(ix)<3 or not fits:
            continue
        contexts.append((eligible[i],row,ix,fits))
    return pairs, contexts


@torch.inference_mode()
def stage(home, max_input):
    root = home/('quantity-rule-controller' if max_input==10 else 'quantity-rule-small')
    dest = root/'upload'
    dest.mkdir(parents=True,exist_ok=True)
    film = home/'quantity-sign-890'
    film.mkdir(exist_ok=True)
    cache = film/'material.npz'
    if not cache.exists():
        with ProcessPoolExecutor(4) as pool:
            rows = list(pool.map(one,[(home,c,k,890) for c in range(4) for k in range(4)]))
        ids,_,decks = map(np.array,zip(*rows))
        np.savez_compressed(cache,ids=ids,decks=decks)
    with np.load(cache) as z:
        ids,decks = z['ids'],z['decks']
    assert np.all(decks == np.arange(1,11))
    pairs,contexts = family(max_input)
    cells = ids%1000000//10000
    rng = np.random.default_rng(890)
    payload = {}
    examples = []
    for p,row,ix,fits in contexts:
        for _ in range(512):
            u,v = fits[rng.integers(len(fits))]
            if rng.integers(2):u,v=v,u
            q = rng.choice(ix[(ix!=u)&(ix!=v)])
            order = [rng.choice(np.flatnonzero(cells==c)) for c in rng.permutation(4)]
            examples.append((p,[u,v,q],row[[u,v,q]],order))
    program, lookup, ends, layouts = (np.array(z) for z in zip(*examples))
    query = pairs[lookup[:,-1]]
    calidx,leftidx,rightidx,outidx = layouts.T
    checks = []
    for seed in (0,1):
        cal,left,right,out = (decks[k,seed] for k in (calidx,leftidx,rightidx,outidx))
        i = np.arange(len(program))[:,None]
        a,b = np.moveaxis(pairs[lookup],-1,0)
        physical = np.stack([left[i,a-1],right[i,b-1],out[i,ends-1]],-1)
        # Identical observed inputs share a candidate table, keeping evaluation bounded.
        args = np.column_stack([cal,physical[:,-1,:2]])
        uniq,reverse = np.unique(args,axis=0,return_inverse=True)
        candidates = calls(frozen_operations(home,seed),uniq[:,:10],uniq[:,10],uniq[:,11])[reverse.reshape(-1)]
        truth = physical[:,-1,2]
        known = candidates[np.arange(len(truth)),program]
        checks.append(float(np.mean(abs(known-truth)<.5)))
        payload.update({f'worked{seed}':physical[:,:2].astype('f'),f'choices{seed}':candidates.astype('f'),f'ending{seed}':truth.astype('f')})
    payload['query'] = query
    path = dest/'episodes.npz'
    np.savez_compressed(path,**payload)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    d = dict(max_input=max_input,qualified=bool(len(contexts)>=8 and min(checks)>=.9),
             sha256=digest,rows=len(program),layouts=ids.tolist(),source_programs=[PROGRAMS[p] for p,_,_,_ in contexts],
             rows_per_rule=512,unambiguous_contexts_per_rule=[len(fits) for _,_,_,fits in contexts],
             source_query_pairs=len(np.unique(query,axis=0)),executor_accuracy=checks)
    (root/'preflight.json').write_text(json.dumps(d,indent=2))
    print(json.dumps(d))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('home',type=Path)
    parser.add_argument('--max-input',type=int,choices=[5,10],default=10)
    args=parser.parse_args()
    stage(args.home.resolve(),args.max_input)
