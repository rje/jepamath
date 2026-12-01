"""Film one-to-one cancellation, then physically join independently cancelled stocks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.quantity_conditional_exam import change_shapes
from dense_motion.quantity_physical_question import TileScene


def joins(bound):
    return [(a,b) for a,b in itertools.product(range(-bound,bound+1),repeat=2) if abs(a+b)<=bound]


class BalanceScene:
    def __init__(self,home,bank,c,k,changed):
        self.scene=TileScene(home,bank,c,k)
        if changed:change_shapes(self.scene)
        self.rng=np.random.default_rng([bank,c,k,950])
        self.good=np.zeros(2,int);self.total=0

    def stocks(self,a,b):
        return [self.rng.choice(np.arange(1,11),n,replace=False).tolist() for n in (a,b)]

    def pair(self,effect,cap):
        common=int(self.rng.integers(0,cap-abs(effect)+1))
        return self.stocks(common+max(0,effect),common+max(0,-effect))

    def frame(self,state):
        return [self.scene.picture(p) for p in state]

    def read(self,images,state):
        result=np.stack([self.scene.read(im) for im in images],axis=1)
        self.good+=(result==list(map(len,state))).all(1);self.total+=1
        return result

    def cancel(self,starting,save=False):
        left,right=[list(side) for side in starting]
        frames=self.frame((left,right))
        first=self.read(frames,(left,right))
        movie=[np.concatenate(frames,1)] if save else []
        while left and right:
            left.pop(int(self.rng.integers(len(left))));right.pop(int(self.rng.integers(len(right))))
            frames=self.frame((left,right))
            if save:movie.append(np.concatenate(frames,1))
        return first,self.read(frames,(left,right)),(left,right),movie

    def join(self,a,b,cap,save=False):
        x,_,one,clip1=self.cancel(self.pair(a,cap),save)
        y,_,two,clip2=self.cancel(self.pair(b,cap),save)
        combined=[[],[]]
        for side in range(2):
            free=self.rng.permutation(np.arange(1,11)).tolist()
            for source in (one[side],two[side]):
                for _ in source:combined[side].append(free.pop())
        _,end,remaining,clip3=self.cancel(combined,save)
        physical=len(remaining[0])-len(remaining[1])
        return x,y,end,physical,(clip1,clip2,clip3)


def board(args):
    home,bank,c,k,training=args
    torch.set_num_threads(1);s=BalanceScene(home,bank,c,k,not training and k%2==1)
    bound=3 if training else 10;cap=5 if training else 10
    folder=home/('quantity-balance' if training else f'quantity-sign-{bank}')
    if training:starts=[s.pair(t,cap) for t in range(-3,4)]
    else:starts=[s.stocks(a,b) for a,b in itertools.product(range(11),repeat=2)]
    source=[];ending=[];physical=[];samples={}
    for i,q in enumerate(starts):
        keep=k==0 and (i in (0,3,6) if training else i in (7*11+2,2*11+7,7*11+7))
        x,y,left,clip=s.cancel(q,keep)
        source.append(x);ending.append(y);physical.append(len(left[0])-len(left[1]))
        if keep:samples[f'cancel{i}']=np.array(clip)
    inputs=[];outputs=[];join_truth=[]
    for a,b in joins(bound):
        keep=k==0 and (a,b)==((2,-3) if training else (6,-8))
        x,y,end,truth,clips=s.join(a,b,cap,keep)
        inputs.append(np.stack((x,y),axis=1));outputs.append(end);join_truth.append(truth)
        if keep:
            for j,clip in enumerate(clips):samples[f'join{j}']=np.array(clip)
    deck=[];order=s.rng.permutation(np.arange(-bound,bound+1))
    for d in order:
        state=s.stocks(max(0,d),max(0,-d))
        deck.append(s.read(s.frame(state),state))
    if samples:np.savez_compressed(folder/f'{c}-balance.npz',**samples)
    return dict(start=source,end=ending,truth=physical,pair=inputs,combined=outputs,join_truth=join_truth,
                deck=deck,deck_order=order,read=s.good/s.total)


def make(home,bank,training):
    folder=home/('quantity-balance' if training else f'quantity-sign-{bank}');folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(board,[(home,bank,c,k,training) for c in range(4) for k in range(8 if training else 6)]))
    z={key:np.array([r[key] for r in rows]) for key in rows[0]}
    if training:
        dest=folder/'upload';dest.mkdir(exist_ok=True)
        rng=np.random.default_rng(bank);source=[];end=[];links=[]
        for x,y in zip(z['start'],z['end']):
            u,v=(rng.permutation(7) for _ in range(2))
            source.append(x[u]);end.append(y[v]);links.append(np.argsort(v)[u])
        path=dest/'conservation.npz'
        # Only two-quantity readings, temporal correspondences and joined end readings go to the fit.
        np.savez_compressed(path,start=np.array(source,dtype='f'),end=np.array(end,dtype='f'),links=links,
            pair=z['pair'].astype('f'),combined=z['combined'].astype('f'),
            origin=z['deck'][z['deck_order']==0].astype('f'))
        good=bool(z['read'].min()>=.95 and (z['join_truth']==np.sum(joins(3),axis=1)).all() and
                  (z['truth']==np.arange(-3,4)).all())
        d=dict(qualified=good,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),layouts=len(rows),correspondences=len(rows)*7,
               physically_joined=len(rows)*len(joins(3)),physical_read=z['read'].mean(0).tolist())
        (folder/'preflight.json').write_text(json.dumps(d,indent=2));print(d,flush=True)
    else:np.savez_compressed(folder/'balance-films.npz',**z)
    return z


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('bank',type=int);args=p.parse_args()
    make(args.home.resolve(),args.bank,args.bank==950)
