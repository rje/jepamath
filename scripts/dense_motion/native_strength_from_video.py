"""Use single-clip motion alone to choose between two frozen grouping thresholds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.constant_area_fit import PairReader
from dense_motion.group_consistency import correct
from dense_motion.native_strong_calibration import GRID, select, contrast
from dense_motion.native_strong_separation import gather, paired_rows

SWITCHES=np.r_[-np.inf,np.arange(0,8.25,.5),np.inf]


def choices(home):
    banks=[]
    for panel in (509,511):
        strength=[]
        for label in ('weak','strong'):
            with np.load(home/f'native-{label}-calibration'/f'{panel}-thresholds.npz') as d:
                strength.append(d['complete'])
        banks.append(strength)
    data=[*banks,[np.concatenate([bank[a] for bank in banks]) for a in (0,1)]]
    return np.array([[[select(source[0][:,s]),select(source[1][:,s]),
                       select(np.concatenate([v[:,s] for v in source]))]
                      for s in (0,1)] for source in data])


@torch.inference_mode()
def measure(root,panel,fit):
    home=root.parent
    n=64 if panel==568 else 96
    heads=[]
    for s in (0,1):
        h=PairReader()
        h.load_state_dict(torch.load(home/'native-forecast-groups/results'/f'{s}-forecast.pt',
                                     weights_only=True,map_location='cpu'))
        heads.append(h.eval())
    # One final slot stores the common threshold comparison.
    flags=np.zeros((n,len(fit),2,2,2,len(SWITCHES)+1),bool)
    verified=0
    for i in range(n):
        c,k=divmod(i,n//4)
        pair=paired_rows(home,panel,panel*1000000+c*200000+k*1000)
        if pair is None:continue
        verified+=1;flags[i]=True
        for a,rows in enumerate(pair):
            for (s,q,t,d,w),row in rows.items():
                x=row['single_forecast'][0]
                max_residual=max(np.linalg.norm(x[:,3:5],axis=1).max(initial=0),
                                 np.linalg.norm(x[:,7:9],axis=1).max(initial=0))
                logits=heads[s](torch.from_numpy(x)).numpy()
                ix,reverse=np.unique(fit[:,s],return_inverse=True)
                wins=np.array([correct(row,logits>GRID[j]) for j in ix])[reverse.reshape(len(fit),3)]
                flags[i,:,a,s,q,:-1] &= np.where(max_residual>SWITCHES,wins[:,1,None],wins[:,0,None])
                flags[i,:,a,s,q,-1] &= wins[:,2]
    if panel in (509,511):
        for a,label in enumerate(('weak','strong')):
            with np.load(home/f'native-{label}-calibration'/f'{panel}-thresholds.npz') as old:
                for f,s in np.ndindex(len(fit),2):
                    for slot,cut in ((len(SWITCHES)-1,0),(0,1),(-1,2)):
                        np.testing.assert_array_equal(flags[:,f,a,s,:,slot],old['complete'][:,s,:,fit[f,s,cut]])
    return flags,verified


def switches(arr):
    # Exclude the shared-cutoff baseline from selection.
    rates=arr[...,:-1].sum((0,1,3))
    return [int(np.flatnonzero(v==v.max())[-1]) for v in rates]


def report(arr,decision,panel):
    result={};ok=True
    for a,s in np.ndindex(2,2):
        original=arr[:,a,s,:,-1]
        chosen=arr[:,a,s,:,decision[s]]
        v=contrast(chosen,original,panel)
        privileged=arr[:,a,s,:,0 if a else len(SWITCHES)-1].sum(0)
        if panel==568:
            absolute=min(v['complete'])>=48
        else:
            absolute=v['complete'][1]>=(72 if a else 48) and v['complete'][1]>=privileged[1]-4
        gate=bool(absolute and v['gain'][1]>=4 and v['lower'][1]>0)
        result[f'{a}_{s}']=dict(**v,known_strength=privileged.tolist(),qualifies=gate)
        ok &= gate
    return result,ok


def run(root):
    fit=choices(root.parent)
    with ProcessPoolExecutor(2) as pool:
        jobs=[pool.submit(measure,root,n,fit) for n in (509,511)]
        panels=[j.result() for j in jobs]
    output={};ok=True
    for i,n in enumerate((509,511)):
        other=1-i
        cut=switches(panels[other][0][:,other])
        record,passed=report(panels[i][0][:,other],cut,n)
        output[n]=dict(verified=panels[i][1],switches=[str(SWITCHES[k]) for k in cut],systems=record)
        ok &= passed and panels[i][1]>=90
    pooled=switches(np.concatenate([v[:,2] for v,_ in panels]))
    summary=dict(qualifies=bool(ok),panels=output,pooled_switches=[str(SWITCHES[k]) for k in pooled])
    (root/'training.json').write_text(json.dumps(summary,indent=2)+'\n')
    if not ok:return
    with ProcessPoolExecutor(16) as pool:
        jobs=[pool.submit(gather,root.parent,568,c,f,strong) for c,f,strong in np.ndindex(4,2,2)]
        for job in jobs:job.result()
    val,verified=measure(root,568,fit[2:])
    report0,passed=report(val[:,0],pooled,568)
    (root/'568.json').write_text(json.dumps(dict(verified=verified,systems=report0,qualifies=bool(verified>=61 and passed)),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    a=p.parse_args();run(a.root)
