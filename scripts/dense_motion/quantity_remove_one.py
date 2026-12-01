"""Test an explicit remove-one-and-match teacher on physically paired stock movies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from resize_lesson.render import build,scene
from dense_motion.quantity_card_binding import credit
from dense_motion.quantity_operator_stocks import render_states
from dense_motion.quantity_range import extract,paths,prepare


def reduce_stock(args):
    original,root,ident,first=args
    dest=root/'films'/f'{ident}.npz'
    invalid=dest.with_suffix('.rejected')
    if dest.exists() or invalid.exists():return
    c=ident%1000000//10000
    data,meta,movies=build(ident,c,True,paths=paths,stock_counts=np.repeat(np.arange(first,first+4),2))
    base=scene(ident,c)
    keep=data['box'].repeat(8,0).repeat(8,1)&~data['hopper']
    clips=[]
    with np.load(original/'films'/dest.name) as saved:
        for k,item in enumerate(meta['meta']):
            source=movies[k][1][::4]
            np.testing.assert_array_equal(source,saved['clips'][k])
            shots,error=render_states(base,item,[ident,k,730],(1,0),keep,data['empty'],source)
            if error:
                invalid.write_text(f'stock {k}: {error}')
                return
            clips.append(shots[0])
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,clips=clips,**{k:data[k] for k in ('empty','box','ring','hopper')})
    tmp.replace(dest)


def evaluate(original,root,first=4,minimum_pairs=2):
    if not json.loads((original/'admission.json').read_text())['qualified']:return False
    ids=json.loads((original/'admission.json').read_text())['selected']
    (root/'films').mkdir(parents=True,exist_ok=True);(root/'features').mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(reduce_stock,[(original,root,i,first) for i in ids]))
    pairs=[(a,b) for a,b in zip(ids[::2],ids[1::2],strict=True)
           if all((root/'films'/f'{i}.npz').exists() for i in (a,b))]
    cells=np.array([(a%1000000)//10000 for a,b in pairs])
    counts=np.bincount(cells.astype(int),minlength=4)
    admission=dict(qualified=bool(counts.min()>=minimum_pairs),pairs_per_cell=counts.tolist(),ids=pairs)
    (root/'admission.json').write_text(json.dumps(admission,indent=2)+'\n')
    if not admission['qualified']:return False
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(extract,[(root,i) for pair in pairs for i in pair]))
    protos=[]
    for directory in (original,root):
        m=[]
        for pair in pairs:
            records=[]
            for ident in pair:
                with np.load(directory/'features'/f'{ident}.npz') as z:
                    records.append(z['emb'][:,0])
            pair_mean=np.mean(records,0)
            m.extend([pair_mean[rank::2] for rank in (0,1)])
        protos.append(np.stack(m))
    full,reduced=protos
    cells=cells.repeat(2)
    names=('correct_side','both_full','both_reduced','reversed_side')
    per_cell=[]
    for c in range(4):
        by_teacher=[]
        for o in range(4):
            if o==c:continue
            ix=np.flatnonzero(cells==c)
            cand=cells==o
            hits=np.zeros((2,2,len(names),3))
            for i in ix:
                for j in (1,2):
                    for method in range(len(names)):
                        scores=[]
                        for d in (-1,1):
                            cases=[(reduced,full) if d==-1 else (full,reduced),
                                   (full,full),(reduced,reduced),
                                   (full,reduced) if d==-1 else (reduced,full)]
                            q,a=cases[method]
                            dist=((q[i,j]-a[cand])**2).sum(-1)
                            scores.append(credit(dist,1)[:,j+d])
                        hits[:,j-1,method]+=np.stack([*scores,scores[0]*scores[1]],axis=-1).mean(0)/len(ix)
            by_teacher.append(hits)
        per_cell.append(np.mean(by_teacher,axis=0))
    result=np.mean(per_cell,axis=0)
    check=bool((result[:,:,0,:2]>=.75).all() and (result[:,:,0,2]>=.65).all() and
               (result[:,:,0,2]-result[:,:,1:3,2].max(2)>=.20).all())
    rec=dict(qualified=check,methods=names,starting_quantities=[first+1,first+2],axes='seed, starting quantity, method, departure/arrival/both',
             scores=result.tolist(),by_camera=np.array(per_cell).tolist(),lessons=len(cells))
    (root/'scores.json').write_text(json.dumps(rec,indent=2)+'\n')
    return check


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path)
    home=p.parse_args().home.resolve()
    if evaluate(home/'quantity-range-wider',home/'quantity-remove-one'):
        fresh=home/'quantity-remove-fresh-full'
        prepare(fresh,730)
        evaluate(fresh,home/'quantity-remove-fresh')
