"""How many filmed layouts could a small, well-located edge correction recover?"""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.group_consistency import correct
from dense_motion.learn_directional_motion import features
from dense_motion.localized_probes import read
from dense_motion.passive_contact_score import load_reader
from dense_motion.passive_proposal_ceiling import outcome


@torch.inference_mode()
def audit(home):
    source=home/'marker-520-selected'
    expected=json.loads((home/'scale-selection-520/final.json').read_text())['paired']
    heads=[load_reader(home/'directional-lesson-517/results'/f'{s}-mixed_vector-8000.pt') for s in range(2)]
    names=['original','uncertain1','uncertain2','random1','random2','any1','any2','possible']
    sums={f'{s}_{q}':{k:0 for k in names} for s,q in np.ndindex(2,2)}
    with np.load(source/'layouts.npz') as saved:
        for n,ident in enumerate(saved['ids']):
            all_ok={k:np.ones(len(names),bool) for k in sums}
            rows=read(source/f'{ident}.pkl.gz')['rows']
            for (s,q,t,d,w),r in rows.items():
                key=f'{s}_{q}'
                assert (r['tr']>=0).all() and np.array_equal(r['tr'],rows[s,1-q,t,d,w]['tr'])
                logits=heads[s](torch.from_numpy(features(r))).numpy()
                edges=logits>0
                if correct(r,edges):
                    continue
                if outcome(r)!='possible':
                    all_ok[key][:]=False
                    continue
                uncertain=np.argsort(abs(logits),kind='stable')[:2]
                rng=np.random.default_rng([520,int(ident),s,q,t,d,w])
                random=rng.permutation(len(edges))[:2]
                singles=set()
                doubles=set()
                for i in range(len(edges)):
                    test=edges.copy()
                    test[i]=~test[i]
                    if correct(r,test):
                        singles.add(i)
                    for j in range(i):
                        test[j]=~test[j]
                        if correct(r,test):
                            doubles.add((j,i))
                        test[j]=~test[j]
                def repair(candidates):
                    return bool(singles.intersection(candidates) or any(tuple(sorted(ab)) in doubles for ab in combinations(candidates,2)))
                all_ok[key] &= [False,repair(uncertain[:1]),repair(uncertain),repair(random[:1]),repair(random),
                                bool(singles),bool(singles or doubles),True]
            for key,ok in all_ok.items():
                assert ok[0]==saved[key+'_mixed_vector'][n,0]
                for name,flag in zip(names,ok):
                    sums[key][name]+=int(flag)
    for key,v in sums.items():
        assert [v['original'],v['possible']]==[expected[key]['complete'][1],expected[key]['possible'][1]]
        for prefix in ('uncertain','random','any'):
            assert v['original']<=v[prefix+'1']<=v[prefix+'2']<=v['any2']<=v['possible']
    proceed=all(2*(v['uncertain2']-v['original'])>=v['possible']-v['original'] and v['uncertain2']>v['random2']
                for key,v in sums.items() if key.endswith('_1'))
    return dict(layouts=64,systems=sums,prioritize_ambiguous=proceed)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    (a.dest/'final.json').write_text(json.dumps(audit(a.dest.parent),indent=2)+'\n')
