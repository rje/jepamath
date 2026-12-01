"""Separate new single-step experience from a supplied starting-quantity carry."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from dense_motion.quantity_learned_update import fit

def load(path,shape):
    with np.load(path) as source:
        arr={k:source[k] for k in source.files}
    assert set(arr)=={'x','start','target'} and arr['x'].shape==shape
    assert arr['start'].shape==arr['target'].shape==shape[:3]
    assert all(np.isfinite(v).all() for v in arr.values())
    return arr

if __name__=='__main__':
    p=ArgumentParser()
    for name in ('single','reversals','arrivals','higher','dest'):p.add_argument(name,type=Path)
    p.add_argument('--reusable',action='store_true')
    p.add_argument('--empty',type=Path)
    p.add_argument('--continuations',type=Path)
    a=p.parse_args()
    single=load(a.single,(1024,2,4,27,3))
    reversals=load(a.reversals,(128,2,4,51,3))
    arrivals=load(a.arrivals,(128,2,4,51,3))
    higher=load(a.higher,(128,2,4,27,3))
    conditions=[('direct-with-four',higher,False),('carry-without-four',None,True),('carry-with-four',higher,True)]
    if a.reusable:
        conditions=[('decoder-only',higher,False),('aligned',higher,False)]
    empty=load(a.empty,(128,2,2,27,3)) if a.empty else None
    if empty is not None:
        conditions=[('direct-with-zero',higher,False)]
    pairs = np.load(a.continuations) if a.continuations else None
    if pairs is not None:
        assert empty is not None and pairs.shape[1] == 5 and not a.reusable
        conditions = [('reset',higher,False),('continue',higher,False)]
    for n,(name,exposure,carry) in enumerate(conditions):
        output=a.dest/name
        output.mkdir(parents=True,exist_ok=True)
        for seed in range(2):
            for arm in ('paired','shuffled','blind'):
                fit(single,seed,arm,output,vary_delay=True,reversals=reversals,arrivals=arrivals,
                    higher_starts=exposure,carry_start=carry,step_offset=n*18000,state_lesson=name if a.reusable else None,empty_starts=empty,
                    continuations=pairs,carry_across=name=='continue')
    (a.dest/'fit.json').write_text(json.dumps(dict(steps_per_arm=3000,conditions=[c[0] for c in conditions],seeds=2,arms=3))+'\n')
