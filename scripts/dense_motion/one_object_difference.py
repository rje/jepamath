"""Assess a one-object change across filmed configurations with identical starting images."""
import argparse
import json
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

from dense_motion.group_consistency import correct
from dense_motion.learn_directional_motion import features
from dense_motion.localized_probes import read
from dense_motion.passive_contact_score import load_reader
from dense_motion.two_weak_probes import components


def refinements(truth):
    rel=truth[:,:,None]==truth[:,None,:]
    count=np.array([len(set(v)) for v in truth])
    return [(i,j) for i,j in permutations(range(len(truth)),2)
            if count[j]==count[i]+1 and not np.any(rel[j]&~rel[i])]


@torch.inference_mode()
def assess(root,panel):
    home=root.parent
    prefix='removal' if panel==522 else 'order'
    heads=[load_reader(home/'additional-removal-lessons/results'/f'{s}-extra-8000.pt') for s in (0,1)]
    bins=defaultdict(list);output={};checks=defaultdict(int)
    for movement in ('lateral','radial'):
        folder=home/f'{prefix}-{panel}-{movement}'
        files=sorted(folder.glob('*.pkl.gz'))
        assert len(files)==64
        for file in files:
            bank=read(file);rows=bank['rows'];worlds=sorted({k[-1] for k in rows})
            n=len(rows[0,0,0,0,0]['tr'])
            truth=np.stack([rows[0,0,0,0,w]['tr'] for w in worlds])
            assert (truth>=0).all()
            pairs=refinements(truth)
            assert len(pairs)==(n-1)*2**(n-2)
            data=defaultdict(list)
            for s,q,t,d in np.ndindex(2,2,2,2):
                pred=[];member=[]
                for w,ref in zip(worlds,truth):
                    r=rows[s,q,t,d,w]
                    np.testing.assert_array_equal(r['tr'],ref)
                    edge=heads[s](torch.from_numpy(features(r))).numpy()>0
                    pred.append(components(r['n'],r['pair'][edge])[0])
                    member.append(correct(r,edge))
                a=np.array(pred);count=np.array([len(set(v)) for v in truth])
                # Each ordered assignment of two different predictions is equiprobable in a random permutation.
                chance=(a[None,:]-a[:,None]==1).sum()/(len(a)*(len(a)-1))
                for i,j in pairs:
                    data[s,q].append([a[j]-a[i]==1,a[i]==count[i] and a[j]==count[j],member[i] and member[j],chance])
            for (s,q),observed in data.items():
                vals=np.asarray(observed);avg=vals.mean(0);all_right=vals[:,:3].all(0)
                for size in (0,n):
                    key=f'{movement}_{s}_{q}_{size}'
                    bins[key].append(np.r_[avg,all_right]);checks[key]+=len(vals)
    for key,values in bins.items():
        v=np.asarray(values);n=len(v);boot=np.random.default_rng(panel).integers(n,size=(10000,n))
        delta=v[:,0]-v[:,3]
        output[key]=dict(layouts=n,contrasts=checks[key],means=v[:,:4].mean(0).tolist(),every=v[:,4:].sum(0).astype(int).tolist(),
                         paired_gain_over_shuffle=[float(delta.mean()),*np.quantile(delta[boot].mean(1),[.025,.975]).tolist()])
    return dict(panel=panel,means_order=['change_by_one','both_counts','both_memberships','shuffled_change_by_one'],results=output)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('panel',type=int,choices=(522,523));a=p.parse_args()
    (a.root/f'{a.panel}.json').write_text(json.dumps(assess(a.root,a.panel),indent=2)+'\n')
