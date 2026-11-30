"""Measure how often the initial detector and candidate radius can represent true rigid edges."""
from itertools import product
from pathlib import Path
import argparse,json
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe

def score(root):
    ids=[];archive={}
    for c in range(4):
        b=np.load(root/f'cell-{c}.npz')
        for k,ident in enumerate(b['ids']):
            ids.append(ident)
            for s,n in product((0,1),(2,3)):
                row=[]
                for w,world in enumerate(product((0,1),repeat=n)):
                    start=b[f'{s}_{n}_{k}'][w,0]
                    start=start[np.isfinite(start).all(1)]
                    truth=b[f'physical{n}'][k,w]
                    dist=cdist(start,truth);a,j=linear_sum_assignment(dist)
                    mapping={int(v):int(u) for u,v in zip(a,j,strict=True) if dist[u,v]<=4}
                    complete=len(start)==len(truth)==len(mapping)
                    required=bad=absent=0
                    for g,loose in enumerate(world):
                        if loose:continue
                        required+=1
                        if 2*g not in mapping or 2*g+1 not in mapping:absent+=1
                        elif np.linalg.norm(start[mapping[2*g]]-start[mapping[2*g+1]])>12:bad+=1
                    # Reconstructability requires correct identities even when counts agree by chance.
                    row.append([complete,complete and not (bad or absent),required,bad,absent])
                archive.setdefault(f'{s}_{n}',[]).append(row)
    assert len(set(ids))==64
    rd=draws(4,16,421361);out={}
    for key,v in archive.items():
        a=np.array(v,dtype=float)
        out[key]=dict(mapped=describe(a[:,:,0].mean(1),rd),all_worlds_reconstructable=describe(a[:,:,1].all(1),rd),
                      direct_reconstructable=describe(a[:,:,1].mean(1),rd),
                      missed_by_radius=describe(a[:,:,3].sum(1)/a[:,:,2].sum(1),rd),
                      missed_by_start=describe(a[:,:,4].sum(1)/a[:,:,2].sum(1),rd))
    (root/'coverage-trace.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);score(p.parse_args().root)
