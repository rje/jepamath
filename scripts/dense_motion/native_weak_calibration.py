"""Test a global weak threshold; diagnose whether one threshold fits both amplitudes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from dense_motion.native_strong_calibration import GRID, counts, select, contrast
from dense_motion.native_strong_separation import gather


def screen(root):
    panels=(509,511)
    weak=[counts(root,n,strong=False) for n in panels]
    strong=[]
    for n in panels:
        with np.load(root.parent/'native-strong-calibration'/f'{n}-thresholds.npz') as d:
            np.testing.assert_array_equal(d['grid'],GRID)
            strong.append(d['complete'])
    report={}
    passed=True
    for i,n in enumerate(panels):
        w,verified=weak[i];s=strong[i]
        report[n]=dict(verified=verified,seeds={})
        passed &= verified>=90
        for seed in (0,1):
            other_w=weak[1-i][0][:,seed]
            other_s=strong[1-i][:,seed]
            options=[select(other_w),select(other_s),select(np.concatenate([other_w,other_s]))]
            primary=contrast(w[:,seed,:,options[0]],w[:,seed,:,16],n)
            gate=(primary['complete'][1]>=48 and primary['gain'][1]>=6 and primary['lower'][1]>0
                  and primary['gain'][0]>=-2)
            passed &= gate
            report[n]['seeds'][seed]=dict(primary=primary,possible_weak=w[:,seed].any(-1).sum(0).tolist(),
                cutoffs=GRID[options].tolist(),qualifies=gate,
                across_strengths=[dict(weak=w[:,seed,:,j].sum(0).tolist(),strong=s[:,seed,:,j].sum(0).tolist()) for j in options])
    combined=np.concatenate([v for v,_ in weak])
    pooled=[select(combined[:,s]) for s in (0,1)]
    out=dict(qualifies=bool(passed),cross_bank=report,pooled=GRID[pooled].tolist(),
             cutoff_order=['weak-fit','strong-fit','both-strengths-fit'])
    (root/'training.json').write_text(json.dumps(out,indent=2)+'\n')
    if not passed:return
    with ProcessPoolExecutor(8) as pool:
        jobs=[pool.submit(gather,root.parent,566,c,f,False) for c,f in np.ndindex(4,2)]
        for job in jobs:job.result()
    flags,verified=counts(root,566,strong=False)
    records={};confirmed=verified>=61
    for seed,j in enumerate(pooled):
        val=contrast(flags[:,seed,:,j],flags[:,seed,:,16],566)
        confirmed &= min(val['complete'])>=48 and val['gain'][1]>=6 and val['lower'][1]>0
        records[seed]=val
    (root/'566.json').write_text(json.dumps(dict(verified=verified,seeds=records,qualifies=bool(confirmed)),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    args=p.parse_args();screen(args.root)
