"""Commit independent four-film lessons and a separate exposure-matched demonstration pool."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.quantity_balance_films import BalanceScene,joins


def layout(args):
    home,j=args;torch.set_num_threads(1)
    rng=np.random.default_rng([978,j,414]);cell=int(rng.integers(4))
    scene=BalanceScene(home,978,cell,j,False)
    pairs=joins(3);choices=rng.choice(len(pairs),1 if j<96 else 36,replace=False)
    inputs=[];ends=[];truth=[]
    for c in choices:
        a,b=pairs[c];retain=j in (0,96) and not inputs
        x,y,z,total,frames=scene.join(a,b,5,retain)
        if total!=a+b:raise ValueError('Physical composition error')
        if retain:np.savez_compressed(home/'quantity-four-joins'/f'join-{j}.npz',**{f'phase{k}':f for k,f in enumerate(frames)})
        inputs.append(np.stack((x,y),axis=1));ends.append(z);truth.append(total)
    return inputs,ends,truth,scene.good/scene.total


def stage(home):
    root=home/'quantity-four-joins';folder=root/'upload';folder.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(layout,[(home,j) for j in range(128)]))
    data={}
    for col,key in [(0,'pair'),(1,'combined')]:
        small=np.concatenate([r[col] for r in rows[:96]],axis=0)
        data['small_'+key]=small.reshape(24,4,*small.shape[1:]).astype('f')
        data['extra_'+key]=np.concatenate([r[col] for r in rows[96:]],axis=0).astype('f')
    path=folder/'joins.npz';np.savez_compressed(path,**data)
    read=np.array([r[3] for r in rows])
    result=dict(qualified=bool(read.min()>=.95),bank=978,panels=24,small_distinct_layouts=96,
                extra_layouts=32,extra_films=len(data['extra_pair']),accurate_reads=read.mean(0).tolist(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (root/'preflight.json').write_text(json.dumps(result,indent=2));print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);a=p.parse_args();stage(a.home.resolve())
