"""Create complementary physical operand stocks with the exact same paths as their union."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from dense_motion.quantity_operator_stocks import render_states
from dense_motion.quantity_range import paths
from resize_lesson.render import build,scene,Reject


PAIRS=((2,2),(2,3),(3,2),(2,4),(3,3),(4,2),(3,4))


def sample(args):
    root,cell,k,bank=args
    ident=bank*1000000+10000*cell+k
    file=root/f'{ident}.npz'
    def reject(reason):
        return dict(ident=ident,cell=cell,qualified=False,reason=reason)
    training = bank == 758
    pairs = PAIRS[:6] if training else PAIRS
    totals = [a+b for a,b in pairs] + ([4,5] if training else [8])
    try:data,meta,movies=build(ident,cell,True,paths=paths,stock_counts=totals)
    except Reject as exc:return reject(str(exc))
    keep=data['box'].repeat(8,0).repeat(8,1)&~data['hopper']
    base=scene(ident,cell)
    union=[];pair_movies=[];identities=[]
    for i,(a,b) in enumerate(pairs):
        source=movies[i][1][::4]
        order=np.random.default_rng([ident,i,750]).permutation(a+b)
        # Retain the suffix of the permutation, then its complementary prefix.
        left_ids=order[b:];right_ids=order[:b]
        assert not set(left_ids)&set(right_ids) and len(left_ids)==a and len(right_ids)==b
        np.testing.assert_array_equal(np.sort(np.r_[left_ids,right_ids]),np.arange(a+b))
        left,reason=render_states(base,meta['meta'][i],None,(b,0),keep,data['empty'],source,order=order)
        if reason:return reject(f'{a}+{b} left or union: {reason}')
        right,reason=render_states(base,meta['meta'][i],None,(a,),keep,data['empty'],source,order=order[::-1])
        if reason:return reject(f'{a}+{b} right: {reason}')
        union.append(left[1]);pair_movies.append([left[0],right[0]])
        identities.append([left_ids.tolist(),right_ids.tolist()])
    extra = {}
    if not training:
        union.append(union[-1]);pair_movies.append(pair_movies[-1][::-1]);identities.append(identities[-1][::-1])
        foil,reason=render_states(base,meta['meta'][7],[ident,7,750],(0,),keep,data['empty'],movies[7][1][::4])
        if reason:return reject('eight-object foil: '+reason)
        extra['eight'] = foil[0]
    tmp=file.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,unions=np.stack(union),operands=np.stack(pair_movies),**extra,
                        empty=data['empty'],box=data['box'],hopper=data['hopper'],ring=data['ring'])
    tmp.replace(file)
    return dict(ident=ident,cell=cell,qualified=True,object_ids=identities,minimum_core=int(meta['core']))


def run(home):
    decisions=[home/name/'independent/decision.json' for name in ('quantity-inferred-code','quantity-ending-calibration')]
    if not any(p.exists() and json.loads(p.read_text())['qualified'] for p in decisions):return
    root=home/'quantity-union-pilot';root.mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool:rows=list(pool.map(sample,[(root,c,k,750) for c,k in np.ndindex(4,2)]))
    cells=np.bincount([r['cell'] for r in rows if r['qualified']],minlength=4)
    data=dict(qualified=bool(cells.min()>=1),per_cell=cells.tolist(),operand_pairs=[*PAIRS,(4,3)],rows=rows)
    (root/'admission.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path)
    run(p.parse_args().home.resolve())
