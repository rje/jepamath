"""Teach the established removal task with independent apparent aspect changes."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dense_motion.quantity_neighboring_cargo import fit, render_example, silhouette


def stretch(image, rng):
    from scipy.ndimage import label, zoom
    mask = image > 0
    y, x = np.where(mask)
    crop = image[y.min():y.max()+1, x.min():x.max()+1]
    along, across = rng.uniform(1.1, 2.1), rng.uniform(.28, .75)
    factors = (along, across) if rng.random() < .5 else (across, along)
    varied = zoom(crop, factors, order=0, prefilter=False)
    if not varied.size or label(varied > 10, np.ones((3, 3)))[1] != 1:
        raise ValueError('resampled silhouette lost connectivity')
    return silhouette(varied)


def prepare(original, out):
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(185710)
    with np.load(original) as f:
        before, after, centers = [f[key].copy() for key in ('before', 'after', 'centers')]
    changed = 0
    for family, i in np.ndindex(before.shape[:2]):
        if i % 8 not in (0, 1, 6, 7):
            continue
        first = after[family, i].copy()
        removed = before[family, i] - first
        a, b = np.argwhere(first > 0), np.argwhere(removed > 0)
        direction = b.mean(0) - a.mean(0)
        direction /= np.linalg.norm(direction)
        gap = cKDTree(a).query(b)[0].min()
        for _ in range(100):
            try:
                v = render_example(stretch(first, rng), stretch(removed, rng), direction, gap, rng.integers(-3, 4, size=2))
            except (ValueError, AssertionError):
                continue
            before[family, i], after[family, i], centers[family, i] = v
            changed += 1
            break
        else:
            raise ValueError(f'Could not stretch {family}/{i}')
    assert changed == before.shape[0] * before.shape[1] // 2 == 1024
    np.savez_compressed(out, before=before, after=after, centers=centers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'fit'))
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.data, args.out)
        return
    path = args.data / 'paired.npz'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == Path(__file__).with_name('stretched-cargo-inputs.sha256').read_text().strip()
    with np.load(path) as f:
        examples = tuple(f[k] for k in ('before', 'after', 'centers'))
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in (0, 1):
        fit(examples, args.out, seed, 'stretched', step_offset=2500*seed)
    (args.out/'fit.json').write_text(json.dumps(dict(sha256=digest, seeds=2, steps=2500))+'\n')


if __name__ == '__main__':
    main()
