"""Is a false join passing through redundant candidate links outside local neighborhoods?"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import json
from pathlib import Path
import pickle

import numpy as np
from dense_motion.group_consistency import correct
from dense_motion.two_weak_probes import components

REPEATS=16


def forest(n,pairs,order):
    parent=list(range(n));chosen=np.zeros(len(order),bool)
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for j in order:
        a,b=map(find,pairs[j])
        if a!=b:
            parent[b]=a;chosen[j]=True
    return chosen


@lru_cache(maxsize=512)
def random_forests(n,endpoints):
    pairs=np.asarray(endpoints,dtype=int).reshape(-1,2)
    keep=[]
    for i in range(REPEATS):
        rng=np.random.default_rng([20261201,17,i,n,*pairs.ravel()])
        keep.append(forest(n,pairs,rng.permutation(len(pairs))))
    return np.stack(keep)


def scene(path):
    with gzip.open(path,'rb') as f:rows=pickle.load(f)
    flags=np.ones((2,2,2,2+REPEATS),bool)
    stats=np.zeros((2,2,2,8),int)
    for (a,q,t,s,d,w),r in rows.items():
        n,pairs=r['n'],r['pair'];yes=r['logits'][1]>0
        original=correct(r,yes)
        flags[a,s,q,0]&=original
        spatial=forest(n,pairs,np.argsort(r['x'][:,0],kind='stable'))
        cyclic=not spatial.all()
        edges=yes&spatial
        right=correct(r,edges) if np.any(yes!=edges) else original
        flags[a,s,q,1]&=right
        expected=len(set(r['tr']))
        first,old=components(n,pairs[yes]);second,new=components(n,pairs[edges])
        altered=not np.array_equal(old[:,None]==old,new[:,None]==new)
        cut=first<expected
        stats[a,s,q]+=[1,cyclic,cut,cyclic and cut,altered,not original and right,original and not right,second<expected]
        if cyclic and yes.any():
            keep=random_forests(n,tuple(map(tuple,pairs)))
            patterns,inverse=np.unique(yes&keep,axis=0,return_inverse=True)
            flags[a,s,q,2:]&=np.array([correct(r,p) for p in patterns])[inverse]
        else:flags[a,s,q,2:]&=original
    return flags,stats


def run(root):
    summaries=[];ok=True
    for panel in (509,511):
        files=sorted((root/str(panel)).glob('*.pkl.gz'))
        with ProcessPoolExecutor(8) as pool:
            flags,stats=map(np.stack,zip(*pool.map(scene,files)))
        with np.load(root/f'{panel}-layouts.npz') as z:
            np.testing.assert_array_equal(flags[...,0],z['flags'][...,1,:].all(-1))
        totals=flags.sum(0);random=totals[...,2:].mean(-1)
        diff=np.stack([totals[...,1]-totals[...,0],totals[...,1]-random],axis=-1)
        ok &= bool((totals[...,1]>=72).all() and (diff[1,:,:,0]>=-2).all() and (diff[0,:,1]>=0).all())
        summaries.append(diff[0,:,1])
        out=dict(verified=len(files),arms=['full','spatial','16 random replicates'],complete=totals.tolist(),
                 differences=diff.tolist(),random_mean=random.tolist(),gained=(flags[...,1]&~flags[...,0]).sum(0).tolist(),
                 lost=(flags[...,0]&~flags[...,1]).sum(0).tolist(),counts=stats.sum(0).tolist(),
                 metrics=['queries','cyclic','full_undercount','cyclic_undercount','changed_partition','rescued','lost','spatial_undercount'])
        (root/f'links-{panel}.json').write_text(json.dumps(out,indent=2)+'\n')
    (root/'links-decision.json').write_text(json.dumps(dict(qualifies=bool(ok and (np.mean(summaries,axis=0)>=4).all())))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
