"""Evaluate learned-unit arithmetic with visual coordinates in both teaching and test lessons."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np

from dense_motion.quantity_exact_code import lessons
from dense_motion.quantity_operator_sign import evaluate_lessons
from dense_motion.quantity_range import extract,prepare
from dense_motion.quantity_range_score import score


def panel(root,source,bank,small,tag):
    admission=json.loads((source/'admission.json').read_text())
    out=root/tag;out.mkdir(exist_ok=True)
    if not admission['qualified']:
        (out/'decision.json').write_text(json.dumps(dict(qualified=False,reason='Insufficient physical layouts'))+'\n')
        return False
    ids=admission['selected'];home=root.parent
    with np.load(home/'quantity-unit-code/results/unit.npz') as z:w=z['w'][:,:,0]
    (source/'sum-features').mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(partial(extract,pre_readout=True),[(source,i) for i in ids]))
    values=[];derived=out/'perception'
    (derived/'features').mkdir(parents=True,exist_ok=True)
    (derived/'admission.json').write_text(json.dumps(admission,indent=2)+'\n')
    for i in ids:
        with np.load(source/'sum-features'/f'{i}.npz') as z:
            v=np.einsum('itsf,sf->its',z['summed'],w)
            values.append(v[:,0])
            np.savez_compressed(derived/'features'/f'{i}.npz',emb=np.repeat(v[...,None],32,-1),area=z['area'],counts=z['counts'])
    data=lessons(ids,np.array(values),bank)
    if not small:
        score(derived,bank,include_operator=False)
        p=json.loads((derived/'perception.json').read_text())['checks']
        if not (p['sign'] and p['area_coverage'] and p['area_disagreement']):
            (out/'decision.json').write_text(json.dumps(dict(qualified=False,reason='Number-code perception coverage missed',checks=p),indent=2)+'\n')
            return False
    for name,weights in [('visual',root/'results'),('exact_reference',home/'quantity-exact-code/results')]:
        sub=out/name;sub.mkdir(exist_ok=True)
        evaluate_lessons(home,data,bank,sub,2 if small else 4,weights)
    z=json.loads((out/'visual/scores.json').read_text());joint=np.array(z['both_assignments'])
    gain=joint[...,0]-joint[...,1]
    good=z['qualified'] and (small or bool((gain>=.20).all()))
    (out/'decision.json').write_text(json.dumps(dict(qualified=good,behavior=z['qualified'],joint_gain=gain.tolist(),layouts=len(ids)),indent=2)+'\n')
    return good


def run(root):
    home=root.parent
    small=home/'quantity-inferred-small'
    prepare(small,746,first=2)
    kept=panel(root,small,746,True,'small')
    extra=panel(root,home/'quantity-range-wider',722,False,'development')
    if kept and extra:
        fresh=home/'quantity-inferred-confirm'
        prepare(fresh,748)
        panel(root,fresh,748,False,'independent')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    run(p.parse_args().root.resolve())
