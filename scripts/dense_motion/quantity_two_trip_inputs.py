"""Summarize observed color changes for the complete two-trip forecast."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np


def codes(rgb):
    return (rgb[...,0]>>6)*16+(rgb[...,1]>>6)*4+(rgb[...,2]>>6)


def histogram(images):
    flat=codes(images).reshape(-1,images.shape[-2])
    return np.asarray([np.bincount(row,minlength=64) for row in flat],dtype=np.float32).reshape(*images.shape[:-2],64)


def timeline(q, visible):
    # Find active pixels separately for each history. Their union within that
    # history changes only execution time: inactive pixels cancel exactly.
    observations=[]
    for movie in q:
        ref=movie[0]
        region=np.any(np.any(movie!=ref,axis=0),axis=-1)&visible
        current=codes(movie[:,region]);initial=current[0]
        series=[]
        for c in current:
            changed=c!=initial
            gained=np.bincount(c[changed],minlength=64)
            lost=np.bincount(initial[changed],minlength=64)
            series.append(np.concatenate([gained-lost,gained]))
        observations.append(series)
    return np.asarray(observations,dtype='int16')


def summarize(args):
    path,sha=args
    if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:raise ValueError('Changed scene archive')
    with np.load(path) as d:
        q=d['queries'];box=d['box'].repeat(8,0).repeat(8,1)
        roi=box & ~d['hopper'];visible=~(box|d['hopper'])
        initial=histogram(q[:,0][:,roi])
        assert np.all(initial==initial[0])
        observed=timeline(q[:,:51],visible)
        # When the last covered frame is repeated the first reference is also
        # that covered frame; to preserve the original initial scene reference,
        # use the per-history step-50 features for ablation replacements.
        assert np.all(observed[:,-1]==observed[0,-1])
        target=histogram(q[:,-4:][:,:,roi]).mean(1)-initial
        row=dict(x=observed,target=target,initial=initial[0],seed=int(path.stem))
        if 'alternatives' in d:
            row['banks']=(histogram(d['alternatives'][:,:,roi]).mean(1)-initial[0]).reshape(4,4,64)
        return row


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);p.add_argument('archive',type=Path)
    a=p.parse_args()
    for split,manifest,section in [('fit','payload','fit'),('test','heldout','rows')]:
        rows=json.loads((a.archive/manifest/'manifest.json').read_text())[section]
        with ProcessPoolExecutor(max_workers=8) as pool:
            data=list(pool.map(summarize,[(a.archive/split/r['file'],r['sha256']) for r in rows],chunksize=4))
        out=a.study/('upload' if split=='fit' else 'evaluation');out.mkdir(exist_ok=True)
        np.savez_compressed(out/(split+'.npz'),**{k:np.asarray([r[k] for r in data]) for k in data[0]})
        print(split,len(rows),flush=True)
