"""Recover dense weak labels for the identical training snapshots, with fresh scoring-only panels."""
import argparse,hashlib,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from dense_motion.quantity_pulse_movies import backgrounds
from dense_motion.quantity_removal_movies import movie,decode_regions


def initialize(package):
    global _BACKGROUNDS
    _BACKGROUNDS=backgrounds(package)


def train_example(i):
    clip,empty,_,_=movie(np.random.default_rng(739134+i),_BACKGROUNDS,i%11)
    regions,_=decode_regions(clip,empty)
    targets=np.zeros((24,32),dtype='i2');coverage=np.zeros_like(targets)
    for j,r in enumerate(regions,1):
        occupied=r[::4,::4]
        targets[occupied]=j;coverage+=occupied
    targets[coverage!=1]=0
    return clip[0],empty,targets


def pack(home):
    previous=home/'quantity-pulse-votes';out=home/'quantity-region-votes'
    assert json.loads((previous/'region-grid.json').read_text())['selected']==4
    assert json.loads((previous/'region-source.json').read_text())['qualified']
    package=previous/'upload/real-localized.npz'
    with ProcessPoolExecutor(6,initializer=initialize,initargs=(package,)) as pool:
        rgb,empty,regions=map(np.stack,zip(*pool.map(train_example,range(352),chunksize=4)))
    with np.load(previous/'upload/removal.npz') as f:
        assert np.array_equal(rgb,f['images']) and np.array_equal(empty,f['empty'])
        perm=f['control']
    upload=out/'upload';upload.mkdir(parents=True,exist_ok=True)
    path=upload/'regions.npz';np.savez_compressed(path,ids=regions,control=perm)
    bgs=backgrounds(package)
    for seed in (86121,65139):
        rng=np.random.default_rng(seed);frames=[];empties=[];masks=[]
        for k in [6+i%5 for i in range(40)]+[0]*10:
            clip,empty,ids,_=movie(rng,bgs,k)
            frames.append(clip[0]);empties.append(empty);masks.append(ids)
        np.savez_compressed(out/f'test-{seed}.npz',images=frames,empty=empties,ids=masks)
    p=dict(qualified=True,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),train_snapshots=len(rgb),test_seeds=[86121,65139],crowded_per_draw=40)
    (out/'preflight.json').write_text(json.dumps(p,indent=2));print(p)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);a=p.parse_args();pack(a.home)
