"""Select one shared grouping cutoff per detector using whole ordinary-video layouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.constant_area_fit import PairReader
from dense_motion.group_consistency import correct
from dense_motion.native_forecast_groups import rows_for
from dense_motion.native_strong_separation import gather

GRID = np.arange(-4.,4.125,.25)


def select(flags):
    counts=flags.sum((0,1))
    ties=np.flatnonzero(counts==counts.max())
    return int(min(ties,key=lambda i:(abs(GRID[i]),GRID[i])))


def contrast(adapted,base,panel):
    diff=adapted.astype(int)-base
    sample=np.random.default_rng(panel).integers(len(diff),size=(10000,len(diff)))
    lo,hi=np.quantile(diff[sample].sum(1),[.025,.975],axis=0)
    return dict(complete=adapted.sum(0).tolist(),original=base.sum(0).tolist(),gain=diff.sum(0).tolist(),
                lower=lo.tolist(),upper=hi.tolist())


@torch.inference_mode()
def counts(root,panel,*,strong=True):
    n=96 if panel in (509,511) else 64
    schedule="strong" if strong else "early"
    home=root.parent
    flags=np.zeros((n,2,2,len(GRID)),bool)
    heads=[]
    for seed in (0,1):
        h=PairReader()
        h.load_state_dict(torch.load(home/'native-forecast-groups/results'/f'{seed}-forecast.pt',
                                     weights_only=True,map_location='cpu'))
        heads.append(h.eval())
    verified=0
    for i in range(n):
        cell,rank=divmod(i,n//4)
        filename=home/f'native-{schedule}-rotation-{panel}'/f'{panel*1000000+cell*200000+rank*1000}.pkl.gz'
        if not filename.is_file():
            assert filename.with_name(f'{filename.name.split(".")[0]}.rejected').is_file()
            continue
        rows=rows_for(filename)
        if rows is None:continue
        verified+=1
        flags[i]=True
        for (s,q,t,d,w),row in rows.items():
            options=np.flatnonzero(flags[i,s,q])
            if not len(options):continue
            x=row['single_forecast'][0]
            logits=heads[s](torch.from_numpy(x)).numpy()
            edges=logits[None,:]>GRID[options,None]
            configurations,index=np.unique(edges,axis=0,return_inverse=True)
            good=np.array([correct(row,e) for e in configurations])
            flags[i,s,q,options]=good[index]
    if panel in (509,511):
        with np.load(home/'native-strong-separation'/f'{panel}-layouts.npz') as old:
            np.testing.assert_array_equal(flags[:,:,:,16],old['complete'][:,int(strong),:,:,0])
    np.savez_compressed(root/f'{panel}-thresholds.npz',complete=flags,grid=GRID)
    return flags,verified


def screen(root):
    data=[counts(root,p) for p in (509,511)]
    report={}
    qualified=True
    for i,panel in enumerate((509,511)):
        other=data[1-i][0]
        flags,verified=data[i]
        qualified &= verified>=90
        table={}
        for seed in (0,1):
            j=select(other[:,seed])
            rep=contrast(flags[:,seed,:,j],flags[:,seed,:,16],panel)
            success=(rep['complete'][1]>=72 and rep['gain'][1]>=4 and rep['lower'][1]>0 and rep['gain'][0]>=-2)
            qualified &= success
            table[seed]=dict(threshold=GRID[j],**rep,possible=flags[:,seed].any(-1).sum(0).tolist(),qualifies=success)
        report[panel]=dict(verified=verified,seeds=table)
    both=np.concatenate([a for a,_ in data])
    pooled=[select(both[:,s]) for s in (0,1)]
    (root/'training.json').write_text(json.dumps(dict(qualifies=bool(qualified),cross_bank=report,
                                               pooled=[float(GRID[v]) for v in pooled]),indent=2)+'\n')
    if not qualified:return
    with ProcessPoolExecutor(8) as pool:
        jobs=[pool.submit(gather,root.parent,564,c,f,True) for c,f in np.ndindex(4,2)]
        for job in jobs:job.result()
    flags,verified=counts(root,564)
    records={}
    confirmed=verified>=61
    for s,j in enumerate(pooled):
        val=contrast(flags[:,s,:,j],flags[:,s,:,16],564)
        confirmed &= min(val['complete'])>=48 and val['gain'][1]>=4 and val['lower'][1]>0
        records[s]=val
    (root/'564.json').write_text(json.dumps(dict(verified=verified,seeds=records,qualifies=bool(confirmed)),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    args=p.parse_args();screen(args.root)
