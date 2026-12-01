"""Score complete connected partitions of visual regions against filmed pair departures."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import torch
from dense_motion.stop_rule_fit import fit

LOCK='repaint-partitions-lock.json'
METHODS=('informed','graph_ceiling','hierarchy_ceiling','film_choice')


def save(root,name,report):
    (root/f'{name}.json').write_text(json.dumps(report,indent=2)+'\n')


def record(row,scores,cutoff):
    from dense_motion.group_consistency import correct
    from dense_motion.passive_proposal_ceiling import candidates
    from dense_motion.stopping_hierarchy import describe,states

    pairs=row['pair'];pair_key=tuple(map(tuple,pairs.tolist()))
    options=[]
    for k in range(1,row['n']+1):
        groups,linked=candidates(row['n'],k,pair_key)
        options.extend(groups[linked])
    if not options:options=[np.empty(0,int)]
    g=np.stack(options)
    inside=g[:,pairs[:,0]]==g[:,pairs[:,1]]
    chain,bounds=states(row['n'],pairs,scores)
    chain_edges=np.stack([h[pairs[:,0]]==h[pairs[:,1]] for h in chain])
    ordinary=chain_edges[int((bounds>0).sum())]
    informed=chain_edges[int((bounds>cutoff).sum())]
    order=np.argsort((inside!=ordinary).sum(1),kind='stable')
    g,inside=g[order],inside[order]
    nested=(inside[:,None,:]==chain_edges).all(-1).any(-1)
    labels=row['y'];finite=np.isfinite(labels)
    cost=(inside[:,finite]!=(labels[finite]==0)).sum(1)
    right=np.array([correct(row,e) for e in inside])
    original=correct(row,informed)
    x=row['single_forecast'][0]
    # Parallel / transverse deviations at the two late observations, in native pixels.
    motion=np.tanh(np.stack([np.linalg.norm(x[:,3:5],axis=1),np.linalg.norm(x[:,7:9],axis=1),
                            np.abs(x[:,1]),np.abs(x[:,2]),np.abs(x[:,5]),np.abs(x[:,6])],axis=1)/3.)
    features=[]
    for groups,e in zip(g,inside):
        upper=scores[e].min(initial=np.inf);lower=scores[~e].max(initial=-np.inf)
        attrs=[describe(groups,pairs,scores,upper,lower)]
        for mask in (e,~e):
            subset=motion[mask]
            attrs.extend((subset.mean(0),subset.max(0)) if len(subset) else (np.zeros(6),np.zeros(6)))
        features.append(np.concatenate(attrs))
    diagnostic=[original,right.any(),right[nested].any(),right[np.argmin(cost)]]
    return dict(x=np.stack(features).astype('f'),cost=cost.astype('i2'),right=right,nested=nested,
                diagnosis=np.array(diagnostic))


@torch.inference_mode()
def collect(root,panel,a):
    from dense_motion.native_forecast_groups import rows_for
    from dense_motion.native_marker_recovery import readers
    from dense_motion.native_strong_separation import paired_rows
    home=root.parent
    folder=root/f'{panel}-{a}';folder.mkdir(exist_ok=True)
    src=home/('repaint-shared-threshold' if a else 'repaint-weak-grouping')/str(panel)
    heads,cuts=readers(home)
    n=96 if panel in (509,511) else 64
    flags=np.zeros((n,2,2,len(METHODS)),bool);valid=np.zeros(n,bool)
    informative=np.zeros((2,2),int)
    for i in range(n):
        cell,k=divmod(i,n//4);ident=panel*1000000+cell*200000+k*1000
        source=src/f'{ident}.pkl.gz'
        if not source.exists():
            assert source.with_suffix('.rejected').exists()
            continue
        if paired_rows(home,panel,ident) is None:continue
        rows=rows_for(source);assert rows is not None
        out={};flags[i]=True;valid[i]=True
        for key,row in rows.items():
            s,q,t,d,w=key
            logits=heads[s](torch.from_numpy(row['single_forecast'][0])).numpy()
            z=record(row,logits,cuts[s] if a else 0.)
            out[key]=z;flags[i,s,q]&=z['diagnosis']
            informative[s,q]+=int(np.ptp(z['cost'])>0)
        with gzip.open(folder/f'{i}.pkl.gz','wb',compresslevel=2) as f:pickle.dump(out,f,protocol=5)
    if panel in (509,511,572):
        with np.load(home/'native-repaint-student'/f'{panel}-layouts.npz') as old:
            np.testing.assert_array_equal(valid,old['valid'])
            np.testing.assert_array_equal(flags[...,:2],old['flags'][:,a,:,:,1,:])
        if not a:
            with np.load(home/'repaint-merge-order'/f'{panel}-layouts.npz') as old:
                np.testing.assert_array_equal(flags[...,2],old['flags'][...,2])
    np.savez_compressed(root/f'audit-{panel}-{a}.npz',valid=valid,flags=flags)
    totals=flags.sum(0)
    ok=bool(valid.sum()>=(90 if n==96 else 61) and (informative>0).all()
            and (totals[:,1,1]-totals[:,1,3]<=4).all())
    if not a:ok &= bool((totals[:,1,3]-totals[:,1,2]>=(8 if n==96 else 4)).all())
    save(root,f'audit-{panel}-{a}',dict(verified=int(valid.sum()),totals=totals.tolist(),methods=METHODS,
                                        informative=informative.tolist(),qualifies=ok))


def open_layout(path):
    with gzip.open(path,'rb') as f:return pickle.load(f)


def prepare(root):
    studies=[(p,a) for p in (509,511) for a in (0,1)]+[(572,0)]
    with ProcessPoolExecutor(5) as pool:
        jobs=[pool.submit(collect,root,p,a) for p,a in studies]
        for job in jobs:job.result()
    ok=all(json.loads((root/f'audit-{p}-{a}.json').read_text())['qualifies'] for p,a in studies)
    if not ok:
        save(root,'quality',dict(qualifies=False));return
    upload=root/'upload';upload.mkdir(exist_ok=True)
    lock={};sizes={}
    for s in (0,1):
        blocks=[]
        for panel,a in studies[:4]:
            panel_rows=[]
            for f in sorted((root/f'{panel}-{a}').glob('*.pkl.gz')):
                rows=open_layout(f)
                use=[r for key,r in rows.items() if key[0]==s and np.ptp(r['cost'])>0]
                if use:panel_rows.append(use)
            assert len(panel_rows)>=90
            for block in panel_rows:
                for r in block:blocks.append((r,1/(4*len(panel_rows)*len(block))))
        m=max(len(r['x']) for r,_ in blocks);w=blocks[0][0]['x'].shape[1]
        x=np.zeros((len(blocks),m,w),np.float32);valid=np.zeros(x.shape[:2],bool)
        target=np.zeros(x.shape[:2],np.float32);mass=np.zeros(len(blocks))
        for i,(r,weight) in enumerate(blocks):
            num=len(r['cost']);best=r['cost']==r['cost'].min()
            x[i,:num]=r['x'];valid[i,:num]=True;target[i,:num]=best/best.sum();mass[i]=weight
        assert np.isfinite(x).all() and np.allclose(target.sum(1),1.) and np.isclose(mass.sum(),1.)
        f=upload/f'{s}.npz';np.savez_compressed(f,x=x,valid=valid,target=target,weight=mass)
        lock[f.name]=hashlib.sha256(f.read_bytes()).hexdigest();sizes[s]=list(x.shape)
    Path(__file__).with_name(LOCK).write_text(json.dumps(lock,indent=2)+'\n')
    save(root,'quality',dict(qualifies=True,packed_sizes=sizes))


def predict(root,panel):
    n=96 if panel in (509,511) else 64
    flags=np.zeros((n,2,2,2,4),bool);off=np.zeros((2,2,2,2),int)
    weights={(s,name):torch.load(root/'results'/f'{s}-{name}.pt',map_location='cpu',weights_only=True)['weight'].numpy()
             for s in (0,1) for name in ('full','shape')}
    valid=None
    for a in (0,1):
        with np.load(root/f'audit-{panel}-{a}.npz') as evidence:
            if valid is not None:np.testing.assert_array_equal(valid,evidence['valid'])
            valid=evidence['valid']
        for i in np.flatnonzero(valid):
            flags[i,a]=True
            for (s,q,t,d,w),r in open_layout(root/f'{panel}-{a}'/f'{i}.pkl.gz').items():
                full,shape=[r['x'][:,:len(weights[s,m])]@weights[s,m] for m in ('full','shape')]
                # Candidates are preordered by distance to the default grouping, then enumeration order.
                indices=[np.flatnonzero(values>=values.max()-1e-12)[0] for values in
                         (full,np.where(r['nested'],full,-np.inf),shape)]
                hit=r['right'][indices]
                flags[i,a,s,q]&=[*hit,r['diagnosis'][0]]
                off[a,s,q]+=[int(hit[0] and not r['nested'][indices[0]]),int(hit[0])]
    total=flags.sum(0);gain=flags[...,0,None].astype(int)-flags[...,1:]
    idx=np.random.default_rng(panel).integers(n,size=(10000,n))
    lo,hi=np.quantile(gain[idx].sum(1),[.025,.975],axis=0)
    net=gain.sum(0)
    ok=bool(valid.sum()>=(90 if n==96 else 61) and (total[...,0]>=np.array([48,76 if n==96 else 48])[:,None,None]).all()
            and (net[1,:,:,2]>=-2).all() and (net[0,:,0,2]>=-2).all() and (net[0,:,1]>=0).all())
    if n==64:ok &= bool((net[0,:,1]>=[3,6,6]).all() and (lo[0,:,1]>0).all())
    save(root,f'group-{panel}',dict(verified=int(valid.sum()),qualifies=ok,complete=total.tolist(),
            methods=['full','hierarchy_only','shape','informed'],gains=net.tolist(),lower=lo.tolist(),upper=hi.tolist(),
            correct_outside_hierarchy_and_correct_queries=off.tolist()))
    return ok,net[0,:,1]


def screen(root):
    results=[predict(root,p) for p in (509,511)]
    ok=all(v for v,_ in results) and bool((np.mean([g for _,g in results],axis=0)>=[3,6,6]).all())
    save(root,'training',dict(qualifies=ok))


def fresh(root):
    from dense_motion.native_strong_separation import gather
    from dense_motion.repaint_weak_regions import render_bank
    assert json.loads((root/'training.json').read_text())['qualifies']
    with ProcessPoolExecutor(12) as pool:
        jobs=[pool.submit(gather,root.parent,584,c,f,a) for c,f,a in np.ndindex(4,2,2)]
        for j in jobs:j.result()
    for a in (0,1):
        render_bank(root.parent/('repaint-shared-threshold' if a else 'repaint-weak-grouping'),584,strong=bool(a))
        collect(root,584,a)
    predict(root,584)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','train','screen','fresh'))
    p.add_argument('root',type=Path);p.add_argument('out',nargs='?',type=Path);a=p.parse_args()
    if a.mode=='train':fit(a.root,a.out,LOCK)
    else:{'prepare':prepare,'screen':screen,'fresh':fresh}[a.mode](a.root)
