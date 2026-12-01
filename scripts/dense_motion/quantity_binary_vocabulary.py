"""Check whether independently taught cards from two through eight can share a single answer bank."""
import argparse
import json
from pathlib import Path

import numpy as np
from dense_motion.quantity_binary_exam import teach


def run(home):
    confirmed = home/'quantity-binary-addition/independent/decision.json'
    if not confirmed.exists() or not json.loads(confirmed.read_text())['qualified']:
        return
    root = home/'quantity-binary-760'
    mem,maps,ids,origins = teach(root,760)
    cells = ids[:,0]%1000000//10000
    rng = np.random.default_rng(764)
    cards=[];labels=[]
    for roles, addresses in zip(mem,maps):
        # Ground four from operands, and five through eight from independent physical stocks.
        values = np.concatenate([roles[0][addresses[0]],roles[2][addresses[2][1:]]])
        order = rng.permutation(7)
        cards.append(values[np.argsort(order)])
        labels.append(order)
    by_layout=[]
    for i, layouts in enumerate(ids):
        rows=[]
        for r,ident in enumerate(layouts):
            with np.load(root/'values'/f'{ident}.npz') as z:
                large = np.concatenate([z['union'],z['larger']])
                # Score endpoint movies from both independently sourced operand roles.
                queries = [np.concatenate([z[key][origins[i][3*r+role]],large[origins[i][3*r+2][1:]]])
                           for role,key in enumerate(('left','right'))]
            hits=[]
            for j in np.flatnonzero(cells!=cells[i]):
                for view in queries:
                    distance = abs(view[:,:,:,None]-cards[j].T[None,None,:,:])
                    win = distance==distance.min(-1,keepdims=True)
                    truth = labels[j][:,None,None,None]
                    hits.append((np.take_along_axis(win,truth,axis=-1)[...,0]/win.sum(-1)).mean(axis=1))
            rows.append(np.mean(hits,axis=0))
        by_layout.extend(rows)
    rates = np.mean(by_layout,axis=0)
    result=dict(qualified=bool(rates.min()>=.80),layouts=ids.size,quantities=list(range(2,9)),
                axes='quantity, encoder seed',movie_to_card=rates.tolist())
    out=home/'quantity-worked-operation';out.mkdir(exist_ok=True)
    (out/'vocabulary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path)
    run(p.parse_args().home.resolve())
