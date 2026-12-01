"""Fit two ordered visual inputs to observed visual unions, including a shuffled control."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def run(bundle,out):
    file=bundle/'triples.npz'
    digest=hashlib.sha256(file.read_bytes()).hexdigest()
    if digest != Path(__file__).with_name('binary-triples.sha256').read_text().strip():
        raise ValueError('Training bundle differs from the registered physical unions')
    with np.load(file) as z:
        assert z.files == ['triples']
        triples=z['triples']
    assert triples.shape==(144,2,3)
    out.mkdir(parents=True,exist_ok=True)
    weights=[];audit=[]
    for seed in (0,1):
        x=np.column_stack([triples[:,seed,:2],np.ones(len(triples))])
        y=triples[:,seed,2]
        targets=np.stack([y,np.random.default_rng(758+seed).permutation(y)],axis=1)
        w,_,rank,_=np.linalg.lstsq(x,targets,rcond=None)
        assert rank==3 and np.isfinite(w).all()
        weights.append(w.T)
        audit.append(dict(coefficients=w.T.tolist(),rmse=np.sqrt(np.mean((x@w-targets)**2,axis=0)).tolist()))
    np.savez_compressed(out/'binary.npz',weights=np.stack(weights))
    (out/'fit.json').write_text(json.dumps(dict(input_sha256=digest,rows=len(triples),results=audit),indent=2)+'\n')
    print('operator_step 1', flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('bundle',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a.bundle,a.out)
