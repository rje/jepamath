"""Learn from the same neighboring-removal lessons at multiple apparent sizes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from dense_motion.quantity_neighboring_cargo import fit, render_example, silhouette


def prepare(source, original, destination):
    from scipy.ndimage import zoom

    rng = np.random.default_rng(184812)
    scales = np.random.default_rng(20261202)
    with np.load(source) as f:
        patches = f['patches']
    with np.load(original) as f:
        before, after, centers = [f[f'near-{j}'].copy() for j in range(3)]
    changed = np.zeros((2, before.shape[1]), bool)
    for family, bank in enumerate(patches):
        for i in range(before.shape[1]):
            left, right = rng.integers(len(bank), size=2)
            angle = rng.uniform(0, 2*np.pi)
            direction = np.array([np.sin(angle), np.cos(angle)])
            near_gap, wide_gap = rng.integers(2,7), rng.integers(16,23)
            gap = near_gap if i % 2 == 0 else wide_gap
            jitter = rng.integers(-3,4,size=2)
            first, second = bank[left], bank[right]
            unchanged = render_example(silhouette(first),silhouette(second),direction,gap,jitter)
            assert all(np.array_equal(a[family,i], value.astype(a.dtype)) for a,value in zip((before,after,centers),unchanged))
            if i % 4 >= 2:
                continue
            # Use the nearest valid scaled pair if nearest-neighbor sampling fragments a shape.
            # Candidate scales come only from this example's fixed random stream.
            for attempt in range(40):
                a,b = [zoom(image, factor, order=0, prefilter=False) for image,factor in zip((first,second),scales.uniform(.50,.78,size=2))]
                if not a.any() or not b.any():
                    continue
                try:
                    full, reduced, center = render_example(silhouette(a),silhouette(b),direction,gap,jitter)
                except (AssertionError,ValueError):
                    continue
                before[family,i], after[family,i], centers[family,i] = full, reduced, center
                changed[family,i] = True
                break
            if not changed[family,i]:
                raise ValueError(f'No valid resized pair for {family}/{i}')
    assert np.all(changed == (np.arange(before.shape[1]) % 4 < 2))
    np.savez_compressed(destination,before=before,after=after,centers=centers)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    pre=sub.add_parser('prepare')
    for name in ('source','original','destination'):pre.add_argument(name,type=Path)
    train=sub.add_parser('fit')
    train.add_argument('data',type=Path);train.add_argument('output',type=Path)
    args=parser.parse_args()
    if args.action=='prepare':
        prepare(args.source,args.original,args.destination)
        return
    path=args.data/'paired.npz'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==Path(__file__).with_name('compact-cargo-inputs.sha256').read_text().strip()
    with np.load(path) as f:
        examples=tuple(f[k] for k in ('before','after','centers'))
    args.output.mkdir(parents=True,exist_ok=True)
    for seed in (0,1):
        fit(examples,args.output,seed,'scaled',step_offset=2500*seed)
    (args.output/'fit.json').write_text(json.dumps(dict(sha256=digest,seeds=2,steps=2500))+'\n')


if __name__=='__main__':
    main()
