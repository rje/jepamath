"""Learn binary pair targets from filmed removals in equal-material assemblies."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch
from dense_motion.assembly_material import pack
from dense_motion.three_cap_assembly import build,record,load,Reject
from dense_motion.crowded_binding_data import candidates


@torch.inference_mode()
def train_bank(root,c):
    nets=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    banks=[dict(ids=[],x=[],y=[],key=[]) for _ in nets]
    rejected=Counter()
    audit=np.zeros((2,4),int)
    for rank in range(48):
        scale=np.random.default_rng(421823+100*c+rank).uniform(.75,1.25)
        for at in range(1000):
            ident=421000000+c*200000+rank*1000+at
            try:
                z=build(ident,c,rank,scale=scale,matched=True)
                break
            except Reject as e:
                rejected[str(e)]+=1
        else: raise RuntimeError((c,rank,rejected))
        captures={}
        record(captures,z,rank,nets)
        for s,b in enumerate(banks):
            b['ids'].append(ident)
            for w,movie in enumerate(captures[f'{s}_{rank}']):
                n,pairs,x=candidates(movie,16)
                events=captures[f'gone_{s}_{rank}'][w]
                # Ground truth is confined to the label audit below.
                dist=cdist(movie[0,:n],z['physical'][w])
                a,j=linear_sum_assignment(dist)
                anchor={int(i):int(k) for i,k in zip(a,j,strict=True) if dist[i,k]<=4}
                owners=[0,w//2,w//2+w%2]
                for (a,j),feat in zip(pairs,x,strict=True):
                    resolved=events[a].sum()==events[j].sum()==1
                    target=float(events[a].argmax()!=events[j].argmax()) if resolved else np.nan
                    audit[s,0]+=1;audit[s,1]+=int(resolved)
                    if resolved and a in anchor and j in anchor:
                        audit[s,2]+=1;audit[s,3]+=int(target==(owners[anchor[a]]!=owners[anchor[j]]))
                    b['x'].append(feat);b['y'].append(target);b['key'].append([ident,w,a,j])
    for s,b in enumerate(banks):
        np.savez_compressed(root/'upload'/f'{c}-{s}.npz',**b)
    (root/f'train-{c}.json').write_text(json.dumps(dict(rejected=rejected,audit=audit.tolist()))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('c',type=int);p.add_argument('--held',action='store_true')
    a=p.parse_args()
    if a.held:pack(a.root/'held',a.c,422)
    else:train_bank(a.root,a.c)
