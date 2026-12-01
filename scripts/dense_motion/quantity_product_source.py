"""Read product lessons from equal-group movies and independently grounded visual cards."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import label, maximum_filter, center_of_mass
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from dense_motion.quantity_density_exam import load_model
from dense_motion.quantity_equal_groups import materials
from dense_motion.quantity_flat_tiles import movie, PALETTES
from dense_motion.quantity_group_exam import partition
from dense_motion.quantity_group_lessons import tracks_from_maps

PAIRS = list(dict.fromkeys(pair for a in (1, 2) for b in range(2, 6) for pair in ((a, b), (b, a))))


def peaks(heat):
    return label((heat >= .4) & (maximum_filter(heat, 5) == heat), np.ones((3, 3)))[1]


@torch.inference_mode()
def observe(home, clip, empty, seed, assembly=False):
    signal = np.abs(clip.astype('i2') - empty).max(-1).clip(0, 48).astype('f') / 48
    heat = load_model(home/'quantity-high-stock', 'context', seed)(torch.tensor(signal[:, None])).square()[:, 0].numpy()
    total = int(np.median([peaks(f) for f in heat]))
    if not assembly:
        return total
    paths = tracks_from_maps(heat, refine=True)
    groups = partition(home/'quantity-group-lessons', paths, seed, 'observed')
    sizes = np.bincount(groups) if groups is not None else []
    if len(set(sizes)) != 1:
        return [-1, -1, total]
    return [len(sizes), int(sizes[0]), total]


def deliveries(rng, result, empty, arm=0, times=None):
    clips, labels, positions, _ = result
    image = clips[arm,0]
    delta = abs(image.astype('i2')-empty).max(-1)
    foreground = delta > 0
    cc, count = label(foreground, np.ones((3,3)))
    if count != len(positions):
        return None
    centers = center_of_mass(foreground, cc, range(1,count+1))
    d = cdist(positions, centers)
    a,b = linear_sum_assignment(d)
    if d[a,b].max() > 3:
        return None
    order = rng.permutation(np.unique(labels[arm]))
    if times is None:times = np.sort(rng.choice(np.arange(1,11),len(order),replace=False))
    if len(times)!=len(order):raise ValueError("one arrival time required per group")
    timeline = np.repeat(empty[None],12,axis=0)
    for group,when in zip(order,times):
        mask = np.isin(cc, b[labels[arm]==group]+1)
        timeline[when:,mask] = image[mask]
    np.testing.assert_array_equal(timeline[-1],image)
    return timeline


@torch.inference_mode()
def arrival_counts(home, clip, empty, seed):
    # Encode each distinct image once. Frame equality gives no stock or group labels.
    frames, inverse = np.unique(clip, axis=0, return_inverse=True)
    signal = abs(frames.astype('i2')-empty).max(-1).clip(0,48).astype('f') / 48
    net = load_model(home/'quantity-high-stock','context',seed)
    heat = net(torch.tensor(signal[:,None])).square()[:,0].numpy()
    return np.array([peaks(f) for f in heat])[inverse.reshape(-1)]


def arrival_read(home, clip, empty, seed):
    counts = arrival_counts(home,clip,empty,seed)
    changes = np.diff(counts)
    inc = changes[changes>0]
    if counts[0]!=0 or np.any(changes<0) or not len(inc) or len(set(inc))!=1:
        return [-1,-1,int(counts[-1])]
    return [len(inc),int(inc[0]),int(counts[-1])]


def layout(args):
    home, bank, cell, k = args
    torch.set_num_threads(1)
    folder = home/f'quantity-product-{bank}'
    rng = np.random.default_rng([bank, cell, k])
    ident = bank*1000000 + cell*10000 + k
    empty = np.full((128, 128, 3), PALETTES[cell][0], dtype='u1')
    decks = np.full((2,10), -1)
    samples = {}
    for i in range(10):
        try:
            clip = np.array(movie(rng,2,cell,empty,remove_index=0)[1] if bank>=830 and i==0 else movie(rng, i+1, cell, empty))
        except ValueError:
            continue
        decks[:,i] = [observe(home, clip, empty, s) for s in (0,1)]
        if k==0:samples[f'card{i+1}']=clip
    triples = np.full((2,len(PAIRS),3),-1)
    if bank in (822,824,830,832):
        for j,(a,b) in enumerate(PAIRS):
            result = materials(rng,a*b,cell,group_counts=(a,a),require_distinct_motion=bank<830)
            if result is None:continue
            clip = result[0][0]
            if bank>=830:
                clip=deliveries(rng,result,empty)
                if clip is None:continue
                triples[:,j]=[arrival_read(home,clip,empty,s) for s in (0,1)]
                if k==0:
                    for s in (0,1):
                        assert arrival_read(home,np.repeat(clip[-1:],12,0),empty,s)[:2]==[-1,-1]
            else:
                triples[:,j] = [observe(home,clip,empty,s,True) for s in (0,1)]
            if k==0:samples[f'assembly{a}x{b}']=clip
    if samples:np.savez_compressed(folder/f'{ident}-samples.npz',**samples)
    return ident,decks,triples


def run(home,bank):
    study=home/'quantity-product-head'
    if bank in (824,832) and not json.loads((home/f'quantity-product-{bank-2}/decision.json').read_text())['qualified']:return
    if bank in (826,834) and not (study/'results/fit.json').exists():return
    if bank==838 and not json.loads((home/'quantity-product-836/exam.json').read_text())['qualified']:return
    if bank in (828,836) and not json.loads((home/f'quantity-product-{bank-2}/exam.json').read_text())['qualified']:return
    dest=home/f'quantity-product-{bank}';dest.mkdir(exist_ok=True)
    cells=(0,2) if bank in (824,832) else range(4)
    count={822:4,824:16,826:6,828:6,830:4,832:16,834:6,836:6,838:6}[bank]
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(layout,[(home,bank,c,k) for c in cells for k in range(count)]))
    ids,decks,triples=map(np.array,zip(*rows))
    expected=np.array([[a,b,a*b] for a,b in PAIRS])
    card_ok=(decks==np.arange(1,11)).mean(0)
    source_ok=(triples==expected).all(-1).mean(0)
    d=dict(qualified=bool(card_ok.min()>=.75 and (bank in (826,828,834,836,838) or source_ok.min()>=.75)),
           pairs=PAIRS,seed_card_accuracy=card_ok.tolist(),seed_triple_accuracy=source_ok.tolist(),layouts=ids.tolist())
    np.savez_compressed(dest/'source.npz',ids=ids,decks=decks,triples=triples)
    (dest/'decision.json').write_text(json.dumps(d,indent=2)+'\n')
    print(bank,d['qualified'],'card accuracy',card_ok,'source',source_ok,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('bank',type=int,choices=[822,824,826,828,830,832,834,836])
    a=p.parse_args();run(a.home.resolve(),a.bank)
