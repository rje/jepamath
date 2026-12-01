"""Reverse the association between initial object parity and filmed action direction."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from dense_motion.quantity_compose import score
from dense_motion.quantity_compose_shapes import prepare_lessons
from dense_motion.quantity_event_features import encode
from paired_emptying.film import make, Reject


def render(args):
    home,c,n,k=args
    root=home/('quantity-action-four' if n==4 else 'quantity-action-reference')
    ident=716000000+10000*c+100*n+k
    p=root/'films'/f'{ident}.npz'
    bad=p.with_suffix('.rejected')
    if p.exists() or bad.exists():
        return
    try:
        movie,_=make(ident,c,n)
    except Reject as exc:
        bad.write_text(str(exc))
        return
    tmp=p.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**movie)
    tmp.replace(p)


def run(root):
    home=root.parent
    banks=[home/f'quantity-action-{key}' for key in ('four','reference')]
    for b in banks:
        for folder in ('films','events'):
            (b/folder).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(render,[(home,c,n,k) for c in range(4) for n in (3,4,5) for k in range(32)]))
    totals=np.zeros((4,3),int)
    for b in banks:
        for p in (b/'films').glob('*.npz'):
            ident=int(p.stem)%1000000
            totals[ident//10000,ident%10000//100-3]+=1
    passed=bool(totals[:,1].min()>=8 and totals[:,1].sum()>=48 and totals[:,[0,2]].min()>=4 and totals[:,[0,2]].sum(0).min()>=32)
    (root/'admission.json').write_text(json.dumps(dict(qualified=passed,by_camera=totals.tolist()),indent=2)+'\n')
    if not passed:return
    lessons,check=prepare_lessons(home/'quantity-compose-lessons')
    assert check['qualified']
    outcome={}
    for b in banks:
        paths=sorted((b/'films').glob('*.npz'))
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(encode,[(b,p,int(p.stem)%10000//100) for p in paths]))
        score(home,b/'scores.json',b,lessons)
        r=json.loads((b/'scores.json').read_text())
        outcome[b.name]=bool(r['qualified'] and np.asarray(r['one_step']).min()>=.75)
    (root/'comparison.json').write_text(json.dumps(dict(qualified=all(outcome.values()),checks=outcome),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    root=parser.parse_args().root.resolve()
    root.mkdir(exist_ok=True)
    run(root)
