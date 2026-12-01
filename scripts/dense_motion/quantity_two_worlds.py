"""Two distinct physical transition laws on identical sets of initial and final images."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_balance_films import BalanceScene,make,joins
from dense_motion.quantity_balance_fit import encoder,code
from torch.nn import functional as F

WORLDS=('pairing','transfer','unpaired')
STATES=np.array(list(itertools.product(range(6),repeat=2)))


def permutation(groups,rng):
    destination=np.arange(len(groups))
    for value in np.unique(groups):
        group=rng.permutation(np.flatnonzero(groups==value))
        destination[group]=np.roll(group,int(rng.integers(1,len(group))) if len(group)>1 else 0)
    return destination


@torch.inference_mode()
def board(args):
    home,c,k=args;torch.set_num_threads(1)
    scene=BalanceScene(home,960,c,k,False);rng=scene.rng
    sites=[rng.permutation(np.arange(1,11)) for _ in (0,1)]
    def frame(left,right):
        return [scene.scene.picture(order[:len(tokens)].tolist()) for order,tokens in zip(sites,(left,right))]
    initial=[];images=[]
    for a,b in STATES:
        im=frame(range(a),range(b))
        initial.append(scene.read(im,(range(a),range(b))));images.append(im)
    a,b=STATES.T
    destinations=[permutation(a-b,rng),permutation(a+b,rng)]
    samples={};moves=[]
    for kind,perm in enumerate(destinations):
        moved=0
        assert np.array_equal(np.sort(perm),np.arange(len(perm)))
        for i,(a,b) in enumerate(STATES):
            goal_a,goal_b=STATES[perm[i]];left=list(range(a));right=list(range(10,10+b))
            keep=k==0 and (a,b)==(2,3)
            clip=[np.concatenate(images[i],1)] if keep else []
            end=images[i]
            while len(left)!=goal_a:
                if kind==0:
                    if len(left)<goal_a:left.append(len(left));right.append(10+len(right))
                    else:left.pop();right.pop()
                elif len(left)<goal_a:left.append(right.pop())
                else:right.append(left.pop())
                end=frame(left,right)
                if keep:clip.append(np.concatenate(end,1))
            if len(right)!=goal_b or not np.array_equal(end,images[perm[i]]):raise ValueError('Physical film did not reach its required photographed endpoint')
            moved+=int(i!=perm[i])
            if keep:samples[WORLDS[kind]]=np.stack(clip)
        moves.append(moved)
    if samples:np.savez_compressed(home/'quantity-two-worlds'/f'{c}-same-start.npz',**samples)
    u,v=rng.permutation(len(STATES)),rng.permutation(len(STATES))
    start=np.array(initial)[u];end=np.array(initial)[v]
    edges=np.stack([np.argsort(v)[perm[u]] for perm in destinations])
    return start,end,edges,moves,scene.good/scene.total


def stage(home):
    root=home/'quantity-two-worlds';dest=root/'upload';dest.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(board,[(home,c,k) for c in range(4) for k in range(8)]))
    x,y,edges,moves,read=map(np.array,zip(*rows))
    with np.load(home/'quantity-balance/upload/conservation.npz') as z:
        data={k:z[k] for k in ('pair','combined','origin')}
    p=dest/'laws.npz';np.savez_compressed(p,start=x.astype('f'),end=y.astype('f'),links=edges,**data)
    cov=[]
    for j in range(2):
        delta=x[:,:,0]-np.stack([row[order,:, :][:,0] for row,order in zip(y,edges[:,j])])
        cov.append((delta.reshape(-1,2).T@delta.reshape(-1,2)/delta[:,:,0].size).tolist())
    unpaired=x[0,:,0][:,None]-y[0,:,0][None]
    null=unpaired.reshape(-1,2).T@unpaired.reshape(-1,2)/36**2
    result=dict(qualified=bool(read.min()>=.95 and np.min(moves)>=30 and all(np.linalg.matrix_rank(c)==1 for c in cov)),
        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),boards=32,states=36,moving_per_board=moves.mean(0).tolist(),
        exact_matched_image_marginals=True,read=read.mean(0).tolist(),change_covariance=cov,all_unpaired_covariance=null.tolist())
    (root/'preflight.json').write_text(json.dumps(result,indent=2));print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);stage(p.parse_args().home.resolve())
