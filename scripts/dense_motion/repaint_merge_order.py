"""Separate ranking candidate joins from choosing where to stop merging."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.group_consistency import correct
from dense_motion.native_forecast_groups import rows_for
from dense_motion.native_marker_recovery import readers
from dense_motion.passive_proposal_ceiling import outcome
from dense_motion.stopping_hierarchy import describe,states
from dense_motion.stop_rule_score import choose

METHODS=('ordinary','one_cut_per_layout','supplied_count','filmed_edges','frozen_full','frozen_shape','region_limit','shifted_count')


@torch.inference_mode()
def assess(root,panel):
    home=root.parent;weak=home/'repaint-weak-grouping'
    heads,_=readers(home);folder=home/'learning-to-stop-extra/results'
    weights={(s,name):torch.load(folder/f'{s}-{name}.pt',weights_only=True,map_location='cpu')['weight'].numpy()
             for s in (0,1) for name in ('full','shape')}
    n=96 if panel in (509,511) else 64
    valid=np.zeros(n,bool);flags=np.zeros((n,2,2,len(METHODS)),bool)
    rates=np.zeros_like(flags,dtype=float)
    for i in range(n):
        c,k=divmod(i,n//4);ident=panel*1000000+c*200000+k*1000
        path=weak/str(panel)/f'{ident}.pkl.gz'
        if not path.exists():
            assert path.with_suffix('.rejected').exists();continue
        rows=rows_for(path);assert rows is not None
        valid[i]=True;flags[i]=True
        worlds=sorted({key[-1] for key in rows})
        intervals=defaultdict(list);query=defaultdict(list)
        for (s,q,t,d,w),row in rows.items():
            pairs=row['pair'];x=row['single_forecast'][0]
            logits=heads[s](torch.from_numpy(x)).numpy()
            groups,bounds=states(row['n'],pairs,logits)
            j0=int((bounds>0).sum())
            edges=[g[pairs[:,0]]==g[pairs[:,1]] for g in groups]
            views=np.stack([describe(g,pairs,logits,bounds[j-1] if j else np.inf,
                                            bounds[j] if j<len(bounds) else -np.inf) for j,g in enumerate(groups)])
            full,shape=[choose(views,j0,weights[s,name]) for name in ('full','shape')]
            assert np.array_equal(groups[j0][pairs[:,0]]==groups[j0][pairs[:,1]],edges[j0])
            labels=row['y'];known=np.isfinite(labels)
            loss=np.array([(e[known]!=(labels[known]==0)).sum() for e in edges])
            tied=np.flatnonzero(loss==loss.min())
            filmed=tied[np.abs(tied-j0).argmin()]
            hit=np.array([correct(row,e) for e in edges]);assert hit.sum()<=1
            assert hit[j0]==correct(row,logits>0)
            active=np.array([len(np.unique(g)) for g in groups])
            right=int(len(np.unique(row['tr'])))
            shifted=rows[s,q,t,d,worlds[(worlds.index(w)+1)%len(worlds)]]['tr']
            shifted_num=int(len(np.unique(shifted)))
            taught=bool(np.any(hit & (active==right)))
            assert taught==hit.any()
            if taught:
                j,=np.flatnonzero(hit)
                lo=bounds[j] if j<len(bounds) else -np.inf
                hi=bounds[j-1] if j else np.inf
            else:lo,hi=np.inf,-np.inf
            vals=np.array([hit[j0],taught,taught,hit[filmed],hit[full],hit[shape],
                           hit[j0] or outcome(row)=='possible',np.any(hit & (active==shifted_num))])
            intervals[s,q].append((lo,hi));query[s,q].append(vals)
            flags[i,s,q]&=vals
        for s,q in np.ndindex(2,2):
            lo,hi=np.array(intervals[s,q]).T
            flags[i,s,q,1]=lo.max()<hi.min()
            rates[i,s,q]=np.mean(query[s,q],axis=0)
    with np.load(weak/f'{panel}-layouts.npz') as base:
        np.testing.assert_array_equal(flags[...,0],base['flags'][...,0])
        np.testing.assert_array_equal(flags[...,6],base['flags'][...,1])
    assert (flags[...,0]<=flags[...,1]).all() and (flags[...,1]<=flags[...,2]).all()
    assert (flags[...,2]<=flags[...,6]).all() and (flags[...,3]<=flags[...,2]).all()
    total=flags.sum(0)
    diff=flags[...,4,None].astype(int)-flags[...,[0,5]]
    idx=np.random.default_rng(panel).integers(n,size=(10000,n))
    lo,hi=np.quantile(diff[idx].sum(1),[.025,.975],axis=0)
    need=bool(((total[:,1,2]-total[:,1,0])>=12).all()
              and ((total[:,1,2]-total[:,1,3])<=4).all())
    transfer=bool((diff.sum(0)[:,1]>=6).all() and (lo[:,1]>0).all() and (diff.sum(0)[:,0,0]>=-2).all())
    out=dict(verified=int(valid.sum()),methods=METHODS,whole=total.tolist(),
             individual_query_rates={name:rates[valid,...,j].mean(0).tolist() for j,name in enumerate(METHODS) if j!=1},
             frozen_full_gains_over_zero_and_shape=diff.sum(0).tolist(),lower=lo.tolist(),upper=hi.tolist(),
             stopping_opportunity=need,frozen_transfer=transfer)
    np.savez_compressed(root/f'{panel}-layouts.npz',flags=flags,valid=valid,query_rates=rates)
    (root/f'{panel}.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    with ProcessPoolExecutor(3) as pool:
        jobs=[pool.submit(assess,a.root,n) for n in (509,511,572)]
        for j in jobs:j.result()
