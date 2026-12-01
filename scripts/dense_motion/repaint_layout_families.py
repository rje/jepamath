"""Describe grouping difficulty by physical scale and layout family on the same target count."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.group_consistency import correct
from dense_motion.native_forecast_groups import rows_for
from dense_motion.native_marker_recovery import readers
from dense_motion.stopping_hierarchy import states

FAMILIES=('straight','bend','branch')


@torch.inference_mode()
def run(root,panel):
    home=root.parent
    n=96 if panel in (509,511) else 64
    with np.load(home/'repaint-merge-order'/f'{panel}-layouts.npz') as z:
        whole=z['flags'][...,[0,2,6]];valid=z['valid']
    heads,_=readers(home)
    cells=np.zeros((n,2),int);rates=np.zeros((n,2,2,3))
    for i in range(n):
        c,k=divmod(i,n//4);caps=3+(k//4+c)%2
        cells[i]=[(0 if caps==3 else 1+(k+c)%2),(k//2+c)%2]
        if not valid[i]:continue
        rows=rows_for(home/'repaint-weak-grouping'/str(panel)/f'{panel*1000000+c*200000+k*1000}.pkl.gz')
        hits=np.zeros((2,2,3));total=np.zeros((2,2),int)
        for (s,q,t,d,w),row in rows.items():
            assert len(row['tr'])==caps
            if len(set(row['tr']))!=2:continue
            logits=heads[s](torch.from_numpy(row['single_forecast'][0])).numpy()
            groups,bounds=states(row['n'],row['pair'],logits)
            count=np.array([len(set(g)) for g in groups])
            zidx=int((bounds>0).sum());idx=np.flatnonzero(count==2)
            right=False
            if len(idx):
                g=groups[idx[0]];a,b=row['pair'].T
                right=correct(row,g[a]==g[b])
            ordinary=correct(row,logits>0)
            assert not ordinary or (count[zidx]==2 and right)
            hits[s,q]+=[count[zidx]==2,ordinary,right];total[s,q]+=1
        assert (total>0).all()
        rates[i]=hits/total[...,None]
    assert valid.all()
    summaries={}
    for family in range(3):
        for size in range(2):
            pick=(cells[:,0]==family)&(cells[:,1]==size)
            assert pick.any()
            summaries[f'{FAMILIES[family]}-{size}']=dict(n=int(pick.sum()),complete=whole[pick].sum(0).tolist(),
                                                      two_object_queries=rates[pick].mean(0).tolist())
    rng=np.random.default_rng(panel);contrasts={}
    for name,left,right in [('small_minus_large',cells[:,1]==0,cells[:,1]==1),
                            ('branch_minus_bend',cells[:,0]==2,cells[:,0]==1)]:
        v0,v1=rates[left],rates[right]
        differences=v0.mean(0)-v1.mean(0)
        ix=rng.integers(len(v0),size=(10000,len(v0)));jx=rng.integers(len(v1),size=(10000,len(v1)))
        lo,hi=np.quantile(v0[ix].mean(1)-v1[jx].mean(1),[.025,.975],axis=0)
        contrasts[name]=dict(change=differences.tolist(),lower=lo.tolist(),upper=hi.tolist())
    report=dict(panel=panel,layouts=n,complete_metrics=['ordinary','supplied_count','graph_ceiling'],
                two_object_metrics=['ordinary_count','ordinary_count_and_members','supplied_count_members'],
                strata=summaries,contrasts=contrasts)
    (root/f'{panel}.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(root/f'{panel}-layouts.npz',cells=cells,whole=whole,rates=rates)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    with ProcessPoolExecutor(3) as pool:
        jobs=[pool.submit(run,a.root,n) for n in (509,511,572)]
        for j in jobs:j.result()
