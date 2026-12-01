"""Check whether a finite arithmetic language can recognize an unfamiliar physical relation."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import numpy as np
from dense_motion.quantity_deep_rules import PAIRS,PROGRAMS,exact
from dense_motion.quantity_physical_question import propose

METHODS=('three examples','disagreement','random fourth','reversal challenge')


def tasks(matrix):
    names={}
    known=[]
    for i,row in enumerate(matrix):
        if np.any(row<1) or tuple(row) in names:continue
        names[tuple(row)]=i
        known.append((f'program-{i}',row))
    a,b=np.array(PAIRS).T
    unseen=[('smaller stock',np.minimum(a,b)),('larger stock',np.maximum(a,b))]
    assert not any(tuple(v) in names for _,v in unseen)
    return known+unseen


def reverse(support,remaining):
    key=lambda j:(-abs(PAIRS[j][0]-PAIRS[j][1]),PAIRS[j])
    for u in sorted(support,key=key):
        v=PAIRS.index(PAIRS[u][::-1])
        if v in remaining:return v
    return min(remaining,key=key)


def outcome(alive,exam,answer):
    if not len(alive):return [1.,0.,0.,0.]
    available=alive[:,exam]
    if (available[0]<=0).any() or np.any(available!=available[0]):return [0.,1.,0.,0.]
    ok=np.array_equal(available[0],answer[exam])
    return [0.,0.,float(ok),float(not ok)]


def compare(matrix,truth):
    result=[];example=None
    for support in itertools.combinations(range(len(PAIRS)),3):
        sup=list(support);query=sorted(set(range(len(PAIRS)))-set(support))
        matched=matrix[(matrix[:,sup]==truth[sup]).all(1)]
        before=outcome(matched,query,truth)
        if not len(matched):
            result.append([before]*4)
            continue
        active=propose(matched,query)
        challenge=active if active is not None else reverse(sup,query)
        after={j:outcome(matched[matched[:,j]==truth[j]],query,truth) for j in query}
        row=[before,before if active is None else after[active],np.mean(list(after.values()),0),after[challenge]]
        result.append(row)
        if example is None and row[1][-1] and row[3][0]:
            example=dict(worked=[PAIRS[j] for j in sup],endings=truth[sup].tolist(),question=PAIRS[challenge],
                predicted=np.unique(matched[:,challenge]).tolist(),observed=int(truth[challenge]))
    return np.mean(result,0).tolist(),example


def design(home):
    dest=home/'quantity-missing-rule';dest.mkdir(exist_ok=True)
    a,b=np.array(PAIRS).T
    matrix=np.stack([exact(p,a,b) for p in PROGRAMS])
    rows=[]
    for name,truth in tasks(matrix):
        rates,example=compare(matrix,truth)
        rows.append(dict(task=name,rates=rates,example=example))
    d=dict(exact=True,contexts_per_task=2300,methods=METHODS,fields=['rejected','unresolved','correct confidence','false confidence'],rows=rows)
    (dest/'ideal.json').write_text(json.dumps(d,indent=2))
    print([(r['task'],np.array(r['rates'])[:,-1].round(3).tolist(),np.array(r['rates'])[:,0].round(3).tolist()) for r in rows])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);design(p.parse_args().home.resolve())
