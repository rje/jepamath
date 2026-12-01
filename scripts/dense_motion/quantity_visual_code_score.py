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


def project_units(home,source,admission,derived):
    ids=admission['selected']
    with np.load(home/'quantity-unit-code/results/unit.npz') as z:w=z['w'][:,:,0]
    (source/'sum-features').mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(partial(extract,pre_readout=True),[(source,i) for i in ids]))
    values=[]
    (derived/'features').mkdir(parents=True,exist_ok=True)
    (derived/'admission.json').write_text(json.dumps(admission,indent=2)+'\n')
    for i in ids:
        with np.load(source/'sum-features'/f'{i}.npz') as z:
            v=np.einsum('itsf,sf->its',z['summed'],w)
            values.append(v[:,0])
            np.savez_compressed(derived/'features'/f'{i}.npz',emb=np.repeat(v[...,None],32,-1),area=z['area'],counts=z['counts'])
    return values


def panel(root,source,bank,small,tag,calibrated=False):
    admission=json.loads((source/'admission.json').read_text())
    out=root/tag;out.mkdir(exist_ok=True)
    if not admission['qualified']:
        (out/'decision.json').write_text(json.dumps(dict(qualified=False,reason='Insufficient physical layouts'))+'\n')
        return False
    home=root.parent;ids=admission['selected'];derived=out/'perception'
    values=project_units(home,source,admission,derived)
    data=lessons(ids,np.array(values),bank)
    if not small:
        score(derived,bank,include_operator=False)
        p=json.loads((derived/'perception.json').read_text())['checks']
        if not (p['sign'] and p['area_coverage'] and p['area_disagreement']):
            (out/'decision.json').write_text(json.dumps(dict(qualified=False,reason='Number-code perception coverage missed',checks=p),indent=2)+'\n')
            return False
    systems=[('visual',root/'results'),('exact_reference',home/'quantity-exact-code/results')]
    if calibrated:systems.append(('previous',home/'quantity-inferred-code/results'))
    for name,weights in systems:
        sub=out/name;sub.mkdir(exist_ok=True)
        evaluate_lessons(home,data,bank,sub,2 if small else 4,weights)
    z=json.loads((out/'visual/scores.json').read_text());joint=np.array(z['both_assignments'])
    gain=joint[...,0]-joint[...,1]
    good=z['qualified'] and (small or bool((gain>=.20).all()))
    changes=None
    if calibrated:
        ref=json.loads((out/'previous/scores.json').read_text())
        changes=np.array(z['accuracy'])[...,0]-np.array(ref['accuracy'])[...,0]
        if not small:good=good and bool((changes[[0,1],[0,1],[1,0]]>=.10).all())
    (out/'decision.json').write_text(json.dumps(dict(qualified=good,behavior=z['qualified'],joint_gain=gain.tolist(),layouts=len(ids),directional_gain=None if changes is None else changes.tolist()),indent=2)+'\n')
    return good


def run(root,calibrated=False):
    home=root.parent
    small=home/'quantity-inferred-small'
    prepare(small,746,first=2)
    kept=panel(root,small,746,True,'small',calibrated)
    extra=panel(root,home/'quantity-range-wider',722,False,'development',calibrated)
    if kept and extra:
        bank=752 if calibrated else 748
        fresh=home/('quantity-ending-confirm' if calibrated else 'quantity-inferred-confirm')
        prepare(fresh,bank)
        panel(root,fresh,bank,False,'independent',calibrated)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    p.add_argument('--calibrated',action='store_true');args=p.parse_args()
    run(args.root.resolve(),args.calibrated)
