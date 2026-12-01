"""Train and test a single pair decision with equal exposure to both motion scales."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from dense_motion.constant_area_fit import train
from dense_motion.native_forecast_groups import rows_for

HEADS=('mixed','weak','strong')
LOCK='repaint-mixed-strength-lock.json'


def prepare(root):
    from dense_motion.repaint_shared_cutoff import save
    weak=root.parent/'repaint-weak-grouping'
    shared=root.parent/'repaint-shared-threshold'
    assert not json.loads((shared/'cross-bank.json').read_text())['qualifies']
    upload=root/'upload';upload.mkdir(exist_ok=True)
    blocks=[[],[]];hashes={};quality={};passed=True
    for panel in (509,511):
        coverage=np.zeros((2,2,3),int);active=np.zeros(2,int)
        for i in range(96):
            c,k=divmod(i,24);filename=f'{panel*1000000+c*200000+k*1000}.pkl.gz'
            paths=[folder/str(panel)/filename for folder in (weak,shared)]
            if not all(p.is_file() for p in paths):
                assert all(p.is_file() or p.with_suffix('.rejected').is_file() for p in paths)
                continue
            rows=[rows_for(p) for p in paths]
            if any(r is None for r in rows):continue
            assert rows[0].keys()==rows[1].keys()
            for key,left in rows[0].items():
                right=rows[1][key]
                np.testing.assert_array_equal(left['tr'],right['tr'])
                if key[3]==0:
                    np.testing.assert_array_equal(left['pair'],right['pair'])
                    np.testing.assert_array_equal(left['y'],right['y'])
            for s in (0,1):
                slots=[];stats=np.zeros((2,3),int)
                for a,sample in enumerate(rows):
                    part=[v for key,v in sorted(sample.items()) if key[0]==s]
                    y=1-np.concatenate([v['y'] for v in part]);valid=np.isfinite(y)
                    x=np.concatenate([v['single_forecast'][0] for v in part])
                    stats[a]=[(y==1).sum(),(y==0).sum(),len(y)]
                    slots.append((x[valid],y[valid].astype('f')))
                if all(len(y) for x,y in slots):
                    blocks[s].append(slots);coverage[s]+=stats;active[s]+=1
        passed &= bool((active>=90).all() and (coverage[...,:2]>=1000).all()
                       and (coverage[...,:2].sum(-1)/coverage[...,2]>=.95).all())
        quality[panel]=dict(eligible_layouts=active.tolist(),counts=coverage.tolist())
    for s,layouts in enumerate(blocks):
        for name in HEADS:
            modes=(0,1) if name=='mixed' else ((0,0) if name=='weak' else (1,1))
            slots=[layout[a] for layout in layouts for a in modes]
            x,y=map(np.concatenate,zip(*slots))
            count=np.array([len(z[1]) for z in slots])
            table=np.zeros((len(count),count.max()),int)
            for k,(length,start) in enumerate(zip(count,np.cumsum(count)-count)):
                table[k,:length]=np.arange(start,start+length)
            assert np.isfinite(x).all() and np.isin(y,[0,1]).all()
            path=upload/f'{s}-{name}.npz'
            np.savez_compressed(path,x=x,y=y,table=table,count=count)
            hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    if passed:Path(__file__).with_name(LOCK).write_text(json.dumps(hashes,indent=2)+'\n')
    save(root,'quality',dict(qualifies=passed,panels=quality,count_order=['joins','splits','pairs']))


def fit(root,out):
    for i,name in enumerate(HEADS):
        train(root,out,lock=LOCK,arms=[(name,'x','y')],steps=8000,
              training_file='{seed}-'+name+'.npz',step_offset=i*16000)


def held_flags(flags,cuts):
    from dense_motion.repaint_shared_cutoff import position
    return np.stack([flags[:,:,s,:,position(cut)] for s,cut in enumerate(cuts)],axis=2)


def screen(root):
    from dense_motion.repaint_shared_cutoff import GRID,TARGET,choose,evaluate,informed,load,save
    shared=root.parent/'repaint-shared-threshold'
    banks=(509,511);chosen={};cross={};pooled={};ok=True
    for name in HEADS:
        for panel in banks:evaluate(root,panel,name,strong_source=shared,checkpoints=root/'results')
        data=[load(root,name,p)[0] for p in banks]
        pooled[name]=[float(GRID[choose(np.concatenate(data).sum(0)[:,s])]) for s in (0,1)]
        for i,p in enumerate(banks):
            cuts=[float(GRID[choose(data[1-i].sum(0)[:,s])]) for s in (0,1)]
            flags=held_flags(data[i],cuts);chosen[name,p]=flags
            cross[f'{name}-{p}']=dict(cuts=cuts,complete=flags.sum(0).tolist())
    gains=[];over={name:[] for name in HEADS[1:]}
    for p in banks:
        base=informed(shared,p);flags=chosen['mixed',p]
        score=flags.sum(0);diff=score-base.sum(0)
        ok &= bool((score>=TARGET[:,None,:]).all() and (diff[1]>=-2).all()
                   and (diff[0,:,0]>=-2).all() and (diff[0,:,1]>=0).all())
        gains.append(diff[0,:,1])
        for name in HEADS[1:]:
            delta=(flags.sum(0)-chosen[name,p].sum(0))[:,:,1].sum(0)
            over[name].append(delta);ok &= bool((delta>=0).all())
    ok &= bool((np.mean(gains,axis=0)>=6).all() and all((np.mean(v,axis=0)>=6).all() for v in over.values()))
    save(root,'training',dict(qualifies=ok,pooled=pooled,cross=cross,weak_prominent_gain=np.array(gains).tolist(),
        gains_over_single={k:np.array(v).tolist() for k,v in over.items()}))


def fresh(root):
    from dense_motion.repaint_shared_cutoff import evaluate,informed,load,save
    from dense_motion.native_strong_separation import gather
    from dense_motion.repaint_weak_regions import render_bank
    study=json.loads((root/'training.json').read_text());assert study['qualifies']
    shared=root.parent/'repaint-shared-threshold'
    with ProcessPoolExecutor(12) as pool:
        jobs=[pool.submit(gather,root.parent,580,c,f,a) for c,f,a in np.ndindex(4,2,2)]
        for j in jobs:j.result()
    render_bank(root.parent/'repaint-weak-grouping',580)
    render_bank(shared,580,strong=True)
    evaluate(shared,580,'original');base=informed(shared,580)
    scores={}
    for name in HEADS:
        evaluate(root,580,name,strong_source=shared,checkpoints=root/'results')
        flags,valid=load(root,name,580)
        scores[name]=held_flags(flags,study['pooled'][name])
    total=scores['mixed'].sum(0);diff=scores['mixed'].astype(int)-base;gain=diff.sum(0)
    idx=np.random.default_rng(580).integers(64,size=(10000,64))
    lo,hi=np.quantile(diff[idx].sum(1),[.025,.975],axis=0)
    ok=bool(valid.sum()>=61 and (total>=48).all() and (gain[0,:,1]>=6).all()
            and (lo[0,:,1]>0).all() and (gain[1]>=-2).all() and (gain[0,:,0]>=-2).all())
    controls={}
    for name in HEADS[1:]:
        d=(scores['mixed'].astype(int)-scores[name])[:,:,:,1].sum(1)
        l,u=np.quantile(d[idx].sum(1),[.025,.975],axis=0)
        controls[name]=dict(gain=d.sum(0).tolist(),lower=l.tolist(),upper=u.tolist())
        ok &= bool((d.sum(0)>=6).all() and (l>0).all())
    save(root,'580',dict(qualifies=ok,verified=int(valid.sum()),counts={k:v.sum(0).tolist() for k,v in scores.items()},
        gain=gain.tolist(),lower=lo.tolist(),upper=hi.tolist(),controls=controls))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('prepare','train','screen','fresh'))
    p.add_argument('root',type=Path);p.add_argument('out',nargs='?',type=Path)
    a=p.parse_args()
    if a.mode=='train':fit(a.root,a.out)
    else:{'prepare':prepare,'screen':screen,'fresh':fresh}[a.mode](a.root)
