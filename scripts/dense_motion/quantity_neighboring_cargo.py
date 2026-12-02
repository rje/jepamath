"""Learn the visual consequence of removing one of two neighboring silhouettes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_density_fit import network

SIDE = 80
CONNECTIVITY = np.ones((3, 3), bool)


def silhouette(patch):
    y, x = np.nonzero(patch)
    return np.stack([y, x], axis=1), patch[y, x]


def offset_for(first, second, direction, gap):
    # Integer translations admit the first placement along the ray with the required clearance.
    from scipy.spatial import cKDTree
    tree = cKDTree(first)
    for distance in range(1, SIDE):
        offset = np.rint(direction * distance).astype(int)
        clearance = tree.query(second + offset, k=1)[0].min()
        if clearance >= gap:
            return offset
    raise ValueError('Silhouettes do not fit the requested separation')


def render_example(a, b, direction, gap, jitter):
    from scipy.ndimage import label
    coords_a, values_a = a
    coords_b, values_b = b
    offset = offset_for(coords_a, coords_b, direction, gap)
    moved = coords_b + offset
    low = np.minimum(coords_a.min(0), moved.min(0))
    high = np.maximum(coords_a.max(0), moved.max(0))
    assert np.all(high-low < SIDE)
    shift = np.clip((SIDE-1-high-low)//2 + jitter, -low, SIDE-1-high)
    assert np.all(low + shift >= 0) and np.all(high + shift < SIDE)
    first, second = coords_a + shift, moved + shift
    before = np.zeros((SIDE, SIDE), np.uint8)
    before[tuple(first.T)] = values_a
    remaining = before.copy()
    before[tuple(second.T)] = values_b
    delta = before - remaining
    assert np.array_equal(delta[tuple(second.T)], values_b)
    assert label(before > 10, CONNECTIVITY)[1] == 2
    changed = np.argwhere(delta > 10)
    assert label(delta > 10, CONNECTIVITY)[1] == 1
    return before, remaining, changed.mean(0)


def prepare(patches, count=1024):
    sprites = [[silhouette(patch) for patch in family] for family in patches]
    result = {}
    for arm in ('near', 'wide'):
        rng = np.random.default_rng(184812)
        before = np.zeros((2, count, SIDE, SIDE), np.uint8)
        remaining = np.zeros_like(before)
        centers = np.zeros((2, count, 2), np.float32)
        for family in range(2):
            for i in range(count):
                left, right = rng.integers(len(sprites[family]), size=2)
                angle = rng.uniform(0, 2*np.pi)
                direction = np.array([np.sin(angle), np.cos(angle)])
                near_gap, wide_gap = rng.integers(2, 7), rng.integers(16, 23)
                gap = near_gap if arm == 'near' and i % 2 == 0 else wide_gap
                jitter = rng.integers(-3, 4, size=2)
                before[family,i], remaining[family,i], centers[family,i] = render_example(
                    sprites[family][left], sprites[family][right], direction, gap, jitter)
        result[arm] = before, remaining, centers
    return result


def fit(data, destination, seed, arm, step_offset=None):
    if step_offset is None:
        step_offset = (2*seed + int(arm == 'wide'))*2500
    before, after, centers = [torch.as_tensor(a, device='cuda') for a in data]
    torch.manual_seed(778 + seed)
    net = network().cuda(); optimizer = torch.optim.Adam(net.parameters(), lr=.001)
    rand = torch.Generator(device='cuda').manual_seed(1878 + seed)
    grid = torch.arange(SIDE, device='cuda'); yy, xx = torch.meshgrid(grid, grid, indexing='ij')
    batch = torch.arange(48, device='cuda')
    for step in range(1,2501):
        idx = torch.randint(before.shape[1], (48,), generator=rand, device='cuda')
        family = batch % 2
        full = before[family,idx,None].float()/48
        reduced = after[family,idx,None].float()/48
        contextual = ((batch//2+step)%2==0)[:,None,None,None]
        observed = torch.where(contextual, full, full-reduced)
        comparison = torch.where(contextual, reduced, 0.)
        center = centers[family,idx]
        squared_distance = (yy-center[:,0,None,None]).square()+(xx-center[:,1,None,None]).square()
        target = torch.exp(-squared_distance/(2*1.5**2))[:,None]
        a,b=net(torch.cat([observed,comparison])).square().chunk(2)
        effect=a-b
        loss=((effect-target).square().sum((1,2,3))/target.square().sum((1,2,3))).mean()
        loss+=.2*(effect.sum((1,2,3))/target.sum((1,2,3))-1).square().mean()
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        if step%250==0:
            assert torch.isfinite(loss)
            print('operator_step',step_offset+step,float(loss.detach()),flush=True)
    torch.save(net.cpu().state_dict(),destination/f'{seed}-{arm}.pt')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args()
    path=args.data/'paired.npz'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==Path(__file__).with_name('neighboring-cargo-inputs.sha256').read_text().strip()
    with np.load(path) as f:
        examples={arm:tuple(f[f'{arm}-{i}'] for i in range(3)) for arm in ('near','wide')}
    args.output.mkdir(parents=True,exist_ok=True)
    for seed in (0,1):
        for arm in ('near','wide'):fit(examples[arm],args.output,seed,arm)
    (args.output/'fit.json').write_text(json.dumps(dict(sha256=digest,seeds=2,steps=2500,examples_per_family=1024))+'\n')
