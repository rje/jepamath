"""Evaluate one threshold when the physical motion strength is unknown."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.group_consistency import correct
from dense_motion.native_forecast_groups import rows_for
from dense_motion.native_marker_recovery import readers
from dense_motion.native_motion_student import model
from dense_motion.native_strong_separation import gather, paired_rows
from dense_motion.repaint_weak_regions import render_bank

GRID = np.arange(-6., 4.125, .25)
TARGET = np.array([[48], [76]])


def position(value):
    j, = np.flatnonzero(GRID == value)
    return j


def save(root, name, value):
    (root/f'{name}.json').write_text(json.dumps(value, indent=2)+'\n')


@torch.inference_mode()
def evaluate(root, panel, head, *, strong_source=None, checkpoints=None):
    n = 96 if panel in (509,511) else 64
    weak = root.parent/'repaint-weak-grouping'
    nets, cuts = readers(root.parent)
    if head == 'refit':
        nets = [model(weak/'results'/f'{s}-forecast.pt') for s in (0,1)]
    if checkpoints is not None:
        nets = [model(checkpoints/f'{s}-{head}.pt') for s in (0,1)]
    flags = np.zeros((n,2,2,2,len(GRID)), bool)
    valid = np.zeros(n,bool)
    for i in range(n):
        cell, rank = divmod(i,n//4)
        ident = panel*1000000+cell*200000+rank*1000
        if paired_rows(root.parent,panel,ident) is None:
            continue
        valid[i] = True
        flags[i] = True
        for a, path in enumerate((weak,strong_source or root)):
            rows = rows_for(path/str(panel)/f'{ident}.pkl.gz')
            assert rows is not None
            for (s,q,t,d,w), row in rows.items():
                cells = np.flatnonzero(flags[i,a,s,q])
                if not len(cells):
                    continue
                x = torch.from_numpy(row['single_forecast'][0])
                logits = nets[s](x).numpy()
                patterns, inverse = np.unique(logits[None,:]>GRID[cells,None],axis=0,return_inverse=True)
                hit = np.array([correct(row,p) for p in patterns])
                flags[i,a,s,q,cells] = hit[inverse]
    if panel in (509,511) and head == 'original':
        with np.load(root.parent/'native-repaint-student'/f'{panel}-layouts.npz') as z:
            np.testing.assert_array_equal(z['valid'],valid)
            for s in (0,1):
                for a, cut in enumerate((0.,cuts[s])):
                    np.testing.assert_array_equal(flags[:,a,s,:,position(cut)],z['flags'][:,a,s,:,1,0])
    if panel in (509,511) and head == 'refit':
        with np.load(weak/f'group-{panel}-layouts.npz') as z:
            np.testing.assert_array_equal(flags[:,0,:,:,position(0.)],z['complete'][...,0])
    np.savez_compressed(root/f'{head}-{panel}.npz',flags=flags,valid=valid,grid=GRID)


def choose(totals):
    ranks = (totals/TARGET[...,None]).min(axis=(0,1))
    return max(range(len(GRID)),key=lambda j:(ranks[j],totals[...,j].sum(),-abs(GRID[j]),-GRID[j]))


def load(root, head, panel):
    with np.load(root/f'{head}-{panel}.npz') as f:
        return f['flags'],f['valid']


def informed(root, panel):
    flags,_=load(root,'original',panel)
    _,cuts=readers(root.parent)
    base=np.zeros(flags.shape[:-1],bool)
    for s in (0,1):
        base[:,0,s]=flags[:,0,s,:,position(0.)]
        base[:,1,s]=flags[:,1,s,:,position(cuts[s])]
    return base


def screen(root):
    panels=(509,511)
    rows={}
    for name in ('original','refit'):
        banks=[load(root,name,p)[0] for p in panels]
        gains=[];floor=float('inf');qualifies=True;cross={}
        for i,p in enumerate(panels):
            other=banks[1-i].sum(0)
            base=informed(root,p).sum(0)
            v=banks[i].sum(0)
            cross[p]={}
            for s in (0,1):
                j=choose(other[:,s])
                score=v[:,s,:,j];diff=score-base[:,s]
                qualifies &= bool((score>=TARGET).all() and (diff[1]>=-2).all() and diff[0,0]>=-2 and diff[0,1]>=0)
                floor=min(floor,float((score/TARGET).min()))
                cross[p][s]=dict(cut=float(GRID[j]),score=score.tolist(),gain=diff.tolist())
            gains.append([cross[p][s]['gain'][0][1] for s in (0,1)])
        qualifies &= bool((np.mean(gains,axis=0)>=6).all())
        both=np.concatenate(banks).sum(0)
        rows[name]=dict(qualifies=qualifies,worst_normalized=floor,cross=cross,
                        pooled=[float(GRID[choose(both[:,s])]) for s in (0,1)])
    passing=[name for name,v in rows.items() if v['qualifies']]
    best=max(passing,key=lambda name:rows[name]['worst_normalized']) if passing else None
    save(root,'cross-bank',dict(qualifies=bool(best),selected=best,heads=rows))
    return best


def fresh(root):
    release=json.loads((root/'cross-bank.json').read_text())
    assert release['qualifies']
    name=release['selected'];cuts=release['heads'][name]['pooled']
    with ProcessPoolExecutor(12) as pool:
        jobs=[pool.submit(gather,root.parent,578,c,f,strong) for c,f,strong in np.ndindex(4,2,2)]
        for j in jobs:j.result()
    render_bank(root.parent/'repaint-weak-grouping',578)
    render_bank(root,578,strong=True)
    evaluate(root,578,'original')
    if name!='original':evaluate(root,578,name)
    flags,valid=load(root,name,578);base=informed(root,578)
    selected=np.stack([flags[:,:,s,:,position(cut)] for s,cut in enumerate(cuts)],axis=2)
    gain=selected.astype(int)-base
    idx=np.random.default_rng(578).integers(64,size=(10000,64))
    lo,hi=np.quantile(gain[idx].sum(1),[.025,.975],axis=0)
    total=selected.sum(0);net=gain.sum(0)
    ok=bool(valid.sum()>=61 and (total>=48).all() and (net[0,:,1]>=6).all()
            and (lo[0,:,1]>0).all() and (net[1]>=-2).all() and (net[0,:,0]>=-2).all())
    save(root,'578',dict(qualifies=ok,verified=int(valid.sum()),complete=total.tolist(),gain=net.tolist(),
                         lower=lo.tolist(),upper=hi.tolist(),head=name,cut=cuts))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('mode',choices=('original','refit','screen','fresh'))
    args=parser.parse_args()
    if args.mode=='fresh':fresh(args.root)
    elif args.mode=='screen':screen(args.root)
    else:
        for p in (509,511):evaluate(args.root,p,args.mode)
