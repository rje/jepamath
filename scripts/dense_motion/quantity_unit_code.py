"""Estimate one shared object-feature contribution from physical full/reduced training pairs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np



def collect(full,reduced):
    from dense_motion.quantity_range import extract
    admission=json.loads((reduced/'admission.json').read_text())
    assert admission['qualified']
    ids=np.array(admission['ids']).flatten()
    values=[]
    for folder in (full,reduced):
        (folder/'sum-features').mkdir(exist_ok=True)
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(partial(extract,pre_readout=True),[(folder,i) for i in ids]))
        data=[]
        for i in ids:
            with np.load(folder/'sum-features'/f'{i}.npz') as z:data.append(z['summed'])
        values.append(np.stack(data))
    return ids,*values


def prepare(root):
    home=root.parent;ids,full,reduced=collect(home/'quantity-successor-source',home/'quantity-successor-reduced')
    assert len(set(ids))==96 and full.shape==(96,8,2,2,48) and (ids//1000000==732).all()
    diff=full-reduced
    assert np.isfinite(diff).all()
    dest=root/'upload';dest.mkdir(parents=True,exist_ok=True)
    file=dest/'removals.npz';np.savez_compressed(file,difference=diff)
    digest=hashlib.sha256(file.read_bytes()).hexdigest()
    Path(__file__).with_name('quantity-unit-lock.json').write_text(json.dumps({'removals.npz':digest})+'\n')
    (root/'preflight.json').write_text(json.dumps(dict(qualified=True,source_layouts=len(ids),stocks=len(ids)*8,
              matched_endpoints=1536,sha256=digest,source_ids=ids.tolist()),indent=2)+'\n')


def fit(data,out):
    file=data/'removals.npz'
    digest=json.loads(Path(__file__).with_name('quantity-unit-lock.json').read_text())[file.name]
    assert hashlib.sha256(file.read_bytes()).hexdigest()==digest
    with np.load(file) as z:diff=z['difference']
    size=diff.shape[0]*diff.shape[1]
    rng=np.random.default_rng(744)
    flips=rng.permutation(np.repeat([-1.,1.],size//2)).repeat(2)
    y=np.stack([np.ones(2*size),flips],axis=1)
    weights=[];err=[];penalty=[]
    for s in (0,1):
        x=diff[:,:,:,s].reshape(-1,48)
        gram=x.T@x/len(x)
        ridge=.0001*np.trace(gram)/48
        w=np.linalg.solve(gram+ridge*np.eye(48),x.T@y/len(x))
        weights.append(w);err.append(np.mean(abs(x@w-y),axis=0));penalty.append(ridge)
        print('unit_seed',s+1,flush=True)
    out.mkdir(exist_ok=True,parents=True)
    tmp=out/'unit.tmp.npz'
    np.savez_compressed(tmp,w=weights,training_mae=err,ridge=penalty)
    tmp.replace(out/'unit.npz')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.out:fit(a.path,a.out)
    else:prepare(a.path.resolve())
