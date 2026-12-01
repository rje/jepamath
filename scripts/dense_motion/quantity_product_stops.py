"""Extract continue and stop decisions from observed partial physical assemblies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import torch

from dense_motion.quantity_product_source import PAIRS, PALETTES, observe, materials, movie, deliveries, arrival_counts


def layout(args):
    home,cell,k=args;torch.set_num_threads(1)
    rng=np.random.default_rng([842,cell,k])
    empty=np.full((128,128,3),PALETTES[cell][0],dtype='u1')
    decks=np.full((2,5),-1);series=np.full((2,len(PAIRS),12),-1)
    for n in range(1,6):
        clip=np.array(movie(rng,2,cell,empty,remove_index=0)[1] if n==1 else movie(rng,n,cell,empty))
        decks[:,n-1]=[observe(home,clip,empty,s) for s in (0,1)]
    for j,(a,b) in enumerate(PAIRS):
        board=materials(rng,a*b,cell,group_counts=(a,a),require_distinct_motion=False)
        if board is None:continue
        clip=deliveries(rng,board,empty)
        if clip is None:continue
        series[:,j]=[arrival_counts(home,clip,empty,s) for s in (0,1)]
    return 842000000+10000*cell+k,decks,series


def stage(home):
    if not json.loads((home/'quantity-product-840/supplied-loop.json').read_text())['qualified']:return
    dest=home/'quantity-product-stops';up=dest/'upload';up.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(layout,[(home,c,k) for c in (0,2) for k in range(16)]))
    ids,decks,series=map(np.array,zip(*rows));cells=ids%1000000//10000
    correct=np.zeros((len(ids),2,len(PAIRS)),bool);data={};detail=[]
    rng=np.random.default_rng(842)
    for seed in (0,1):
        x=[];y=[];source=[]
        for i,board in enumerate(series[:,seed]):
            for j,frames in enumerate(board):
                changes=np.diff(frames);incs=changes[changes>0]
                if frames[0]!=0 or np.any(changes<0) or len(set(incs))!=1:continue
                observed=len(incs)
                deck=decks[rng.choice(np.flatnonzero(cells!=cells[i])),seed]
                dist=abs(deck-observed);bound=int(deck[rng.choice(np.flatnonzero(dist==dist.min()))])
                correct[i,seed,j]=(bound,observed,int(incs[0]))==(PAIRS[j][0],*PAIRS[j])
                for progress in range(1,observed+1):
                    x.append((bound,progress));y.append(int(progress==observed));source.append(i*len(PAIRS)+j)
        data[f'x{seed}']=np.array(x,dtype='f');data[f'y{seed}']=np.array(y,dtype='f')
        data[f'movie{seed}']=np.array(source)
        detail.append(dict(rows=len(x),unique=len(np.unique(x,axis=0)),labels=np.bincount(y,minlength=2).tolist()))
    np.savez_compressed(dest/'observations.npz',ids=ids,decks=decks,series=series)
    passed=bool(correct.mean(0).min()>=.75 and all(min(d['labels'])>0 for d in detail))
    if passed:np.savez_compressed(up/'stops.npz',**data)
    (dest/'preflight.json').write_text(json.dumps(dict(qualified=passed,rows=detail,pairs=PAIRS,accuracy=correct.mean(0).tolist(),layouts=ids.tolist()),indent=2)+'\n')
    print(passed,detail,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);stage(p.parse_args().home.resolve())
