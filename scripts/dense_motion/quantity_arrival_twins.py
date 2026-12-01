"""Lock endpoint and arrival timing while changing the number of visible group additions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import torch

from dense_motion.quantity_product_source import arrival_counts,deliveries,materials,movie,observe,PALETTES


def one(args):
    home,bank,c,k=args;torch.set_num_threads(1)
    rng=np.random.default_rng([bank,c,k]);ident=bank*1000000+10000*c+k
    stock=np.full((2,2,2,12),-1);physical=np.zeros((2,2,12),int);cards=np.full((2,2),-1)
    accepted=[];examples={}
    other=(c+1+k%3)%4
    for i,n in enumerate((6,8)):
        g=n//2;empty=np.full((128,128,3),PALETTES[other][0],dtype='u1')
        deck=np.array(movie(rng,g,other,empty))
        cards[:,i]=[observe(home,deck,empty,s) for s in (0,1)]
        board=materials(rng,n,c,group_counts=(2,g),require_distinct_motion=False)
        if board is None:accepted.append(False);continue
        empty=board[-1]
        first=int(rng.integers(1,4));last=int(rng.integers(8,11))
        middle=sorted(rng.choice(np.arange(first+1,last),g-2,replace=False).tolist())
        times=([first,last],[first,*middle,last]);clips=[]
        for arm,t in enumerate(times):
            clip=deliveries(rng,board,empty,arm,t)
            if clip is None:break
            physical[i,arm,t]=1
            stock[:,i,arm]=[arrival_counts(home,clip,empty,s) for s in (0,1)]
            clips.append(clip)
        if len(clips)!=2:accepted.append(False);continue
        clips=np.array(clips);np.testing.assert_array_equal(clips[0,[0,-1]],clips[1,[0,-1]])
        assert np.any(clips[0]!=clips[1]);accepted.append(True)
        if k==0:examples[f'twins{n}']=clips
    if examples:np.savez_compressed(home/f'quantity-arrival-{bank}'/f'{ident}-samples.npz',**examples)
    return ident,stock,physical,cards,accepted


def run(home,bank):
    dest=home/f'quantity-arrival-{bank}';dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(one,[(home,bank,c,k) for c in range(4) for k in range(6)]))
    ids,stock,truth,cards,admit=map(np.array,zip(*rows))
    pulses=np.diff(stock,axis=-1,prepend=0)>0
    ok=(pulses==truth[:,None]).all((-1,-2)) & admit[:,None] & (cards==np.array([3,4]))
    valid=bool(ok.mean(0).min()>=.75)
    np.savez_compressed(dest/'pulses.npz',ids=ids,counts=stock,truth=truth,requests=cards,physical=admit)
    (dest/'pilot.json').write_text(json.dumps(dict(qualified=valid,layouts=ids.tolist(),both_histories_exact=ok.mean(0).tolist(),physical=admit.sum(0).tolist()),indent=2)+'\n')
    print(bank,valid,ok.mean(0),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('bank',type=int)
    a=p.parse_args();run(a.home.resolve(),a.bank)
