"""Test fixed permutation-invariant dense detection on new matched paints and layouts."""
import argparse
from collections import Counter
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.color_detection_trace import match
from dense_motion.conditional_image_data import BLUE
from dense_motion.third_group_data import build,load,partition,window,Reject
from dense_motion.chain_length_score import describe,draws


PAINTS={'familiar':None,'blue':BLUE,'magenta':(.9,.36,.68,1.),'gray':(.66,.66,.66,1.)}
PERM=tuple(permutations((0,1,2)))


@torch.inference_mode()
def pack(root,c):
    nets=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    store={};ids=[];bad=Counter()
    for rank in range(16):
        for at in range(1800):
            ident=448000000+c*200000+rank*1000+(at//1000)*65000+at%1000
            try:variants={tag:build(ident,c,rank,direction=1,balanced=True,paint_override=paint,all_poses=True) for tag,paint in PAINTS.items()};break
            except Reject as ex:bad[str(ex)]+=1
        else:raise RuntimeError((c,rank,bad))
        ids.append(ident)
        for tag,z in variants.items():
            frames=z['movies3'][-1]
            # Cap-only deletions give the target centers separately at both poses.
            all_truth=z['all_physical3'][-1]
            np.testing.assert_array_equal(all_truth[0],z['physical3'][-1])
            for ti,t in enumerate((0,4)):
                frame=frames[t];xx=np.stack([frame[:,:,channels] for channels in PERM]);delta=abs(frame.astype(int)-z['empty']).max(-1)>10
                truth=all_truth[t]
                for s,net in enumerate(nets):
                    scores=net(torch.from_numpy(xx)).numpy()
                    for name,p in [('native',scores[0]),('mean',scores.mean(0)),('max',scores.max(0))]:
                        ms=partition(p,window(z))[0];ms=ms[(ms&delta).sum((1,2))>=.5*ms.sum((1,2))]
                        key=f'{s}_{tag}_{name}_{ti}';store.setdefault(key,[]).append(match(ms,truth))
                        if c==rank==s==ti==0:
                            np.savez_compressed(root/f'example-{tag}-{name}.npz',frame=frame,ms=ms,truth=truth)
        print(c,rank,ident,sum(bad.values()),flush=True)
    np.savez_compressed(root/f'cell-{c}.npz',ids=ids,**store)
    (root/f'cell-{c}.json').write_text(json.dumps(dict(ids=ids,rejected=bad))+'\n')


def summarize(root):
    files=[np.load(root/f'cell-{c}.npz') for c in range(4)]
    a={k:np.concatenate([z[k] for z in files]) for k in files[0]};assert len(set(a['ids']))==64 and (a['ids']//1000000==448).all()
    rd=draws(4,16,448911);out={};effects={};gates={}
    for s in (0,1):
        before={}
        for arm in ('native','mean','max'):
            gain=[];absolute=[]
            for tag in PAINTS:
                key=f'{s}_{tag}_{arm}';x=np.stack([a[key+'_'+str(t)] for t in (0,1)],axis=1)
                correct=(x[:,:,0]==6)&(x[:,:,1]==0);joint=correct.all(1)
                out[key]=dict(joint=describe(joint,rd),direct=describe(correct.mean(1),rd),recall=describe(x[:,:,0].mean(1)/6,rd),extras=describe(x[:,:,1].mean(1),rd))
                if arm=='native':before[tag]=joint
                v=joint.astype(float)-before[tag];effects[key]=describe(v,rd)
                if tag in ('blue','magenta'):gain.append(v)
                if tag!='gray':absolute.append(joint.mean()>=.75)
            if arm!='native':
                k=f'{s}_{arm}';e=effects[k+'_gain']=describe(np.mean(gain,axis=0),rd)
                gates[k]=bool(all(absolute) and e[0]>=.20 and e[1]>0 and all(effects[f'{s}_{tag}_{arm}'][0]>=-.05 for tag in ('familiar','gray')))
    np.savez_compressed(root/'layouts.npz',**a);(root/'results.json').write_text(json.dumps(dict(systems=out,effects=effects,gates=gates),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);a=p.parse_args()
    if a.cell is None:summarize(a.root)
    else:pack(a.root,a.cell)
