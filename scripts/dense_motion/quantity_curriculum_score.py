"""Measure the broader curriculum against the registered small and extended vocabulary tasks."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from dense_motion.quantity_compose_shapes import prepare_lessons
from dense_motion.quantity_operator_sign import evaluate_lessons
from dense_motion.quantity_range_score import load_panel, score
from dense_motion.quantity_range import prepare


def extended(root,panel,bank,out,require_gain=True,reference=None,min_gain=.10):
    ids,feat,_,_=load_panel(panel)
    rng=np.random.default_rng(bank)
    cards=[];mem=[];cells=[]
    for i in range(0,len(ids),2):
        for rank in (0,1):
            order=rng.permutation(4);cards.append(order)
            mem.append(feat[i:i+2,rank::2,0].mean(0)[np.argsort(order)])
            cells.append((ids[i]%1000000)//10000)
    lessons=(np.array(mem),np.array(cards),None,np.array(cells))
    out.mkdir(exist_ok=True)
    evaluate_lessons(root.parent,lessons,bank,out,4,root/'results')
    with tempfile.TemporaryDirectory() as d:
        evaluate_lessons(root.parent,lessons,bank,Path(d),4,reference)
        baseline=json.loads((Path(d)/'scores.json').read_text())
    (out/'reference.json').write_text(json.dumps(baseline,indent=2)+'\n')
    current=json.loads((out/'scores.json').read_text())
    joint=np.array(current['both_assignments'])
    gain=np.array(current['accuracy'])[:,0,1,0]-np.array(baseline['accuracy'])[:,0,1,0]
    checks=dict(behavior=current['qualified'],over_shuffle=bool(((joint[...,0]-joint[...,1])>=.20).all()))
    if require_gain:
        checks['gain_five']=bool((gain>=min_gain).all())
    (out/'decision.json').write_text(json.dumps(dict(qualified=all(checks.values()),checks=checks,five_gain=gain.tolist()),indent=2)+'\n')
    return all(checks.values())


def run(root,student=False):
    home=root.parent;out=root/'retention';out.mkdir(exist_ok=True)
    lessons,check=prepare_lessons(home/'quantity-operation-sign-lessons',718)
    assert check['qualified']
    small=evaluate_lessons(home,lessons,718,out,2,root/'results')
    large=extended(root,home/'quantity-range-wider',722,root/'development',require_gain=not student)
    if small and large:
        bank=734 if student else 728
        fresh=home/('quantity-student-confirm' if student else 'quantity-curriculum-confirm')
        prepare(fresh,bank)
        score(fresh,bank,include_operator=False)
        if (fresh/'perception.json').exists() and json.loads((fresh/'perception.json').read_text())['qualified']:
            extended(root,fresh,bank,root/'independent',require_gain=not student)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    p.add_argument('--student',action='store_true')
    args=p.parse_args()
    run(args.root.resolve(),args.student)
