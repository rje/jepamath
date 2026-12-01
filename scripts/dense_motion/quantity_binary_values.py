"""Read physical unions and their operands using the frozen visual unit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_range import measure_clips


def extract(args):
    root, ident = args
    out = root/'values'/f'{ident}.npz'
    if out.exists():
        return
    torch.set_num_threads(1)
    with np.load(root.parent/'quantity-unit-code/results/unit.npz') as z:
        weights = z['w'][:,:,0]
    with np.load(root/f'{ident}.npz') as z:
        info = {k:z[k] for k in ('empty','box','hopper','ring')}
        # Use only the smaller configurations as operand examples, including during examination.
        unions = z['unions']
        operands = z['operands'][:6]
        sets = {'left':operands[:,0], 'right':operands[:,1], 'union':unions[:6]}
        if 'eight' in z:
            sets['larger'] = np.stack([unions[6],z['eight']])
    data = {}
    for name, clips in sets.items():
        features = measure_clips(root.parent, clips, info, True)
        data[name] = np.einsum('itsf,sf->its',features['summed'],weights)
    tmp = out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**data)
    tmp.replace(out)


def run(home,bank):
    root = home/f'quantity-binary-{bank}'
    admission = json.loads((root/'admission.json').read_text())
    if not admission['qualified']:
        return
    ids = admission['selected']
    (root/'values').mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(extract, [(root,i) for i in ids]))
    if bank != 758:
        return
    rows = []
    for ident in ids:
        with np.load(root/'values'/f'{ident}.npz') as z:
            assert set(z.files) == {'left','right','union'}
            rows.append(np.stack([z[k].mean(axis=1) for k in ('left','right','union')],axis=-1))
    triples = np.concatenate(rows)
    assert triples.shape == (144,2,3) and np.isfinite(triples).all()
    target = home/'quantity-binary-addition'
    (target/'upload').mkdir(parents=True,exist_ok=True)
    file = target/'upload'/'triples.npz'
    np.savez_compressed(file,triples=triples)
    check = dict(qualified=True,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),layouts=len(ids),rows=len(triples))
    (target/'preflight.json').write_text(json.dumps(check,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('home',type=Path)
    parser.add_argument('banks',type=int,nargs='+',choices=[758,760,762,766,768,770])
    args=parser.parse_args()
    for bank in args.banks:
        run(args.home.resolve(),bank)
