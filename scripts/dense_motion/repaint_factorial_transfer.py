"""Apply the registered curricula across all four conditions on an already opened bank."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
import json
from pathlib import Path
import pickle
import numpy as np
import torch
from dense_motion.connector_coat_data import painted_owners
from dense_motion.group_consistency import correct
from dense_motion.native_marker_recovery import readers
from dense_motion.repaint_factorial_score import heads
from dense_motion.repaint_factorial_teaching import ordinary_rows
from dense_motion.repaint_scale_displacement import SIZES,owners
from dense_motion.sideways_contact_transfer import coatings,render,settings
from dense_motion.two_weak_probes import components


@torch.inference_mode()
def stage(root,c,k):
    torch.set_num_threads(1)
    dest=root/'586'/f'{586000000+c*200000+k*1000}.pkl.gz'
    if dest.exists():return
    ident=int(dest.name.split('.')[0]);home=root.parent;n=3+(k//4+c)%2
    paint,coats=settings(101+c,k,n,True),coatings(ident,c,k,True)
    nets,_=readers(home);records={};relation=None
    flags=np.ones((2,2,2,2),bool);totals=np.zeros((*flags.shape,3));den=np.zeros(flags.shape,int)
    for i,j,q,t in np.ndindex(2,2,2,2):
        coeff=.48 if i==j else .48*SIZES[j]/SIZES[i]
        renderer=partial(render,sign=t,strength=coeff,early_rotation=True,geometry_scale=SIZES[i])
        film=renderer(ident,c,k,n,paint,coats[q]);truth=owners(film)
        if truth is None:truth=painted_owners(film,ident,c,k,paint,coats[q],renderer)
        assert (truth>=0).all()
        rel=truth[...,None]==truth[...,None,:]
        if relation is None:relation=rel
        np.testing.assert_array_equal(relation,rel);np.testing.assert_array_equal(rel[0],rel[1])
        for s,d,w,row in ordinary_rows(film,truth,home):
            pred=nets[s](torch.from_numpy(row.pop('native_x'))).numpy()>0
            hit=correct(row,pred);flags[i,j,s,q]&=hit
            if len(set(row['tr']))==2:
                num=components(row['n'],row['pair'][pred])[0]
                totals[i,j,s,q]+=[num==2,hit,num-2];den[i,j,s,q]+=1
            records[i,j,q,t,s,d,w]=row
    with np.load(home/'repaint-scale-displacement/586'/f'{ident}.npz') as z:
        np.testing.assert_array_equal(flags,z['flags'][...,0])
        np.testing.assert_array_equal(totals/den[...,None],z['rates'][...,:3])
    tmp=dest.with_suffix('.tmp')
    with gzip.open(tmp,'wb',compresslevel=2) as f:pickle.dump(records,f,protocol=5)
    tmp.replace(dest)


@torch.inference_mode()
def score(root):
    torch.set_num_threads(1)
    cuts=np.array(json.loads((root/'training.json').read_text())['pooled']);native,_=readers(root.parent)
    fitted=heads(root);all_flags=[];all_rates=[]
    for path in sorted((root/'586').glob('*.pkl.gz')):
        with gzip.open(path,'rb') as f:records=pickle.load(f)
        flags=np.ones((2,2,2,2,3),bool);totals=np.zeros((*flags.shape,3));den=np.zeros(flags.shape[:-1],int)
        for (i,j,q,t,s,d,w),row in records.items():
            x=torch.from_numpy(row['x']);two=len(set(row['tr']))==2;den[i,j,s,q]+=two
            for arm,(net,cut) in enumerate(zip([native[s],*fitted[s]],[0.,*cuts[s]],strict=True)):
                edge=net(x).numpy()>cut;hit=correct(row,edge);flags[i,j,s,q,arm]&=hit
                if two:
                    count=components(row['n'],row['pair'][edge])[0]
                    totals[i,j,s,q,arm]+=[count==2,hit,count-2]
        all_flags.append(flags);all_rates.append(totals/den[...,None,None])
    assert len(all_flags)==64
    rates=np.stack(all_rates);effect=rates[...,2,1]-rates[...,1,1]
    report=dict(verified=64,arms=['frozen_weighted','coupled','independent'],complete=np.sum(all_flags,0).tolist(),
                rates=rates.mean(0).tolist(),contrasts={})
    idx=np.random.default_rng(586).integers(64,size=(10000,64));ok=True
    for swap,name in enumerate(('diagonal','off_diagonal')):
        diff=(effect[:,0,swap]+effect[:,1,1-swap])/2
        mean=diff.mean(0);lo,hi=np.quantile(diff[idx].mean(1),[.025,.975],axis=0)
        ok &= bool((mean[:,1]>=.05).all() and (lo[:,1]>0).all()) if swap else bool((mean[:,1]>=-.02).all())
        report['contrasts'][name]=dict(change=mean.tolist(),lower=lo.tolist(),upper=hi.tolist())
    report['practical_off_diagonal']=ok
    (root/'586.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);parser.add_argument('--score',action='store_true');args=parser.parse_args()
    if args.score:score(args.root)
    else:
        (args.root/'586').mkdir(exist_ok=True)
        with ProcessPoolExecutor(10) as pool:
            jobs=[pool.submit(stage,args.root,c,k) for c,k in np.ndindex(4,16)]
            for j in jobs:j.result()
