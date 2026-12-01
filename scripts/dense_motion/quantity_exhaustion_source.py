"""Stage a new comparison lesson using only the visible ending of physical one-to-one matching."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.quantity_physical_question import TileScene


@torch.inference_mode()
def stage_board(args):
    home,c,k=args
    torch.set_num_threads(1)
    rng=np.random.default_rng([936,c,k])
    world=TileScene(home,936,c,k)
    inputs=[];endings=[];audit=[]
    saved={}
    for a in range(1,6):
        for b in range(1,6):
            left=rng.choice(np.arange(1,11),a,replace=False).tolist()
            right=rng.choice(np.arange(1,11),b,replace=False).tolist()
            first=[world.picture(left),world.picture(right)]
            frames=[np.concatenate(first,axis=1)]
            while left and right:
                left.pop(int(rng.integers(len(left))));right.pop(int(rng.integers(len(right))))
                l,r=world.picture(left),world.picture(right)
                frames.append(np.concatenate([l,r],axis=1))
            l_blank=np.array_equal(l,world.blank);r_blank=np.array_equal(r,world.blank)
            if not (l_blank or r_blank):raise ValueError('Physical matching did not end')
            target=2 if l_blank and r_blank else (0 if l_blank else 1)
            inputs.append(np.stack([world.read(im) for im in first],axis=1))
            endings.append(target)
            audit.append(target==(2 if a==b else int(a>b)))
            if k==0 and (a,b) in ((2,4),(4,2),(3,3)):
                saved[f'{a}-{b}']=np.stack(frames)
    if saved:np.savez_compressed(home/'quantity-exhaustion'/f'{c}-films.npz',**saved)
    return inputs,endings,audit


def stage(home):
    root=home/'quantity-exhaustion';dest=root/'upload';dest.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(stage_board,[(home,c,k) for c in range(4) for k in range(8)]))
    x,y,check=map(np.array,zip(*rows))
    truth=np.array([(a,b) for a in range(1,6) for b in range(1,6)])
    read=(x==truth[None,:,None,:]).all(-1).mean((0,1))
    # Uniform pooled class sampling with replacement is done at fit time.
    rng=np.random.default_rng(936)
    order=rng.permutation(y.size)
    file=dest/'exhaustion.npz'
    np.savez_compressed(file,views=x.reshape(-1,2,2)[order].astype('f'),terminal=y.ravel()[order])
    d=dict(qualified=bool(check.all() and read.min()>=.95 and (x>0).all()),read=read.tolist(),
           terminal_agreement=check.mean(),class_counts=np.bincount(y.ravel()).tolist(),layouts=32,rows=int(y.size),
           train_sizes=[1,2,3,4,5],held_sizes=[6,7,8,9,10],sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    (root/'preflight.json').write_text(json.dumps(d,indent=2));print(d)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);stage(p.parse_args().home.resolve())
