"""Film fresh demonstrations and full numeric card decks in the same physical setting."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import label
from dense_motion.quantity_product_source import observe
from dense_motion.quantity_sign_tray import tray
from dense_motion.quantity_three_signs import one
from resize_lesson.render import (Reject, RustBackend, box_tokens, downsample, episode,
                                 hopper_px, jepamath_engine, scene)


def render(base, positions, radii):
    center = np.array(base.scene.box.center)
    sims = []
    for frame in positions:
        items = [(center + xy, r, 'box') for xy, r in zip(frame, radii, strict=True)]
        sim = RustBackend(episode(base, 'quantity card', items), None)
        sim.step_to(.75)
        sims.append(sim.eng)
    rgb, masks = jepamath_engine.render_batch(sims)
    return downsample(rgb, 128), masks[:, ::masks.shape[1]//128, ::masks.shape[2]//128]


def separated(rgb, masks, empty, keep, n):
    for frame, mask in zip(rgb, masks):
        regions, _ = label((abs(frame.astype('i2') - empty).max(-1) > 10) & keep, np.ones((3, 3)))
        components = set(np.flatnonzero(np.bincount(regions.ravel())[1:] >= 3) + 1)
        if len(components) != n:
            return False
        owners = set()
        for body in range(1, n + 1):
            core = (mask == body) & keep
            intersection = components.intersection(np.unique(regions[core]))
            if core.sum() < 8 or len(intersection) != 1:
                return False
            owners.update(intersection)
        if owners != components:
            return False
    return True


@torch.inference_mode()
def deck(args):
    home, cell, k, bank = args
    ident = (bank + 2)*1000000 + cell * 10000 + k
    torch.set_num_threads(1)
    try:
        base = scene(ident, cell)
    except Reject as e:
        return None, str(e)
    rng = np.random.default_rng(ident)
    keep = box_tokens(base).repeat(8, 0).repeat(8, 1) & ~hopper_px(base, 128, 8)[0]
    empty = render(base, [[]], [])[0][0]
    extent = np.minimum(np.asarray(base.scene.box.inner_size) / 2 - .027, [.105, .093])
    grid = np.stack(np.meshgrid(np.linspace(-1,1,4), np.linspace(-1,1,3)), -1).reshape(-1,2) * extent
    readings = np.full((2,10), -1)
    samples = {}
    rejected = []
    for n in range(1,11):
        for attempt in range(32):
            start = grid[rng.permutation(len(grid))[:n]] + rng.uniform(-.007,.007,(n,2))
            shift = rng.uniform(-.006,.006,(n,2))
            radii = rng.uniform(.0105,.0165,n)
            clip, masks = render(base, [start-shift, start, start+shift], radii)
            if separated(clip, masks, empty, keep, n):
                break
        else:
            return None, f'card {n} visibility'
        rejected.append(attempt)
        clip = np.where(keep[None,:,:,None], clip, empty)
        readings[:,n-1] = [observe(home, clip, empty, s) for s in (0,1)]
        samples[f'card{n}'] = clip[1]
    np.savez_compressed(home/f'quantity-sign-{bank}'/f'{ident}-deck.npz', **samples)
    return (ident, readings, rejected), ''


def stage(home, bank):
    if bank == 886:
        for source in (882,883):
            if not json.loads((home/f'quantity-sign-{source}/decision.json').read_text())['fully_printed_pass']:
                return
    dest = home/f'quantity-sign-{bank}'
    flat = home/f'quantity-sign-{bank+1}'
    dest.mkdir(exist_ok=True)
    flat.mkdir(exist_ok=True)
    demos = [[] for _ in range(4)]
    decks = [[] for _ in range(4)]
    audit = []
    with ProcessPoolExecutor(6) as pool:
        for first in range(0,96,3):
            draws = [(home,c,k,bank) for c in range(4) if len(demos[c]) < 6 for k in range(first, first+3)]
            if not draws:
                break
            for ident, reason, values in pool.map(tray, draws):
                audit.append([ident, reason])
                if values is not None:
                    demos[ident % 1000000 // 10000].append((ident, values))
        for first in range(0,96,3):
            draws = [(home,c,k,bank) for c in range(4) if len(decks[c]) < 6 for k in range(first,first+3)]
            if not draws:
                break
            for arg, (row, reason) in zip(draws, pool.map(deck, draws)):
                audit.append([(bank+2)*1000000+arg[1]*10000+arg[2],reason])
                if row is not None:
                    decks[arg[1]].append(row)
        chosen = [r for cell in demos for r in cell[:6]]
        cards = [r for cell in decks for r in cell[:6]]
        outcome = dict(qualified=len(chosen)==len(cards)==24, attempts=audit,
                       selected_demonstrations=[r[0] for r in chosen], selected_decks=[r[0] for r in cards],
                       rejected_card_draws=[r[2] for r in cards])
        (dest/'admission.json').write_text(json.dumps(outcome, indent=2))
        if not outcome['qualified']:
            print('Insufficient physical material', [len(c) for c in demos], [len(c) for c in decks])
            return
        rows = list(pool.map(one, [(home,c,k,bank+1) for c in range(4) for k in range(6)]))
    ids, obs, values = map(np.array, zip(*rows))
    np.savez_compressed(flat/'material.npz', ids=ids, obs=obs, decks=values)
    np.savez_compressed(dest/'material.npz', ids=[r[0] for r in chosen], obs=[r[1] for r in chosen], decks=[r[1] for r in cards])
    print('Selected', len(chosen), len(cards), 'physical deck exact rates', (np.array([r[1] for r in cards])==np.arange(1,11)).mean((0,2)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('home', type=Path)
    p.add_argument('--bank', type=int, default=882, choices=[882,886])
    args = p.parse_args()
    stage(args.home.resolve(), args.bank)
