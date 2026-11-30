"""Upper bound from changing only observed candidate pairs missing in the companion motion."""
import argparse,json
from pathlib import Path

import numpy as np
import torch

from dense_motion.complementary_observations import unique_edges
from dense_motion.group_consistency import correct
from dense_motion.learn_directional_motion import features
from dense_motion.localized_probes import read
from dense_motion.passive_contact_score import load_reader
from dense_motion.passive_proposal_ceiling import candidates
from dense_motion.two_weak_probes import components


def reachable(r,base,free):
    if not free.any() or (r['anchor']<0).any():
        return False
    tr=r['tr']
    n=r['n'];k=len(set(tr))
    if not 0<k<=n:
        return False
    edges=r['pair']
    groups,linked=candidates(n,k,tuple(map(tuple,edges.tolist())))
    same=tr[:,None]==tr
    for g in groups[linked]:
        together=g[edges[:,0]]==g[edges[:,1]]
        if ((base & ~free) & ~together).any():
            continue
        membership=g[r['anchor'],None]==g
        if not np.array_equal(membership@r['ov']>=.5*r['area'],same):
            continue
        revised=np.where(free,together,base)
        if components(n,edges[revised])[0]==k:
            assert correct(r,revised)
            return True
    return False


@torch.inference_mode()
def estimate(root,panel):
    home=root.parent
    results={}
    archive=home/('unseen-angle-518' if panel==518 else 'directional-scale-519')
    tag='mixed_vector' if panel==518 else 'archive'
    models=[load_reader(home/'directional-lesson-517/results'/f'{s}-mixed_vector-8000.pt') for s in (0,1)]
    with np.load(archive/'lateral/layouts.npz') as z:
        for j,ident in enumerate(z['ids']):
            ra,la=[read(home/f'passive-directions-{panel}-{name}'/f'{ident}.pkl.gz') for name in ('radial','lateral')]
            assert ra['starts']==la['starts']
            for key in ra['pixels']:np.testing.assert_array_equal(ra['pixels'][key],la['pixels'][key])
            obs={}
            for (s,q,t,d,w),r in la['rows'].items():
                other=ra['rows'][s,q,t,d,w]
                assert (r['tr']>=0).all() and np.array_equal(r['tr'],other['tr'])
                lateral=unique_edges(r['start'])
                radial={tuple(sorted(ab)) for ab in other['start']}
                free=np.zeros(len(r['pair']),bool)
                for pair,i in lateral.items():
                    free[i]=pair not in radial
                base=models[s](torch.from_numpy(features(r))).numpy()>0
                good=correct(r,base)
                possible=good or reachable(r,base,free)
                k=f'{s}_{q}'
                totals=results.setdefault(k,dict(original=0,attainable=0,missing_edges=0,edges=0,query_repairs=0,missing_by_end=[0,0]))
                totals['edges']+=len(base)
                totals['missing_edges']+=int(free.sum())
                totals['missing_by_end'][d]+=int(free.sum())
                totals['query_repairs']+=int(possible and not good)
                obs[k]=obs.get(k,np.ones(2,bool)) & [good,possible]
            for k,(a,b) in obs.items():
                assert a==z[k+'_'+tag][j,0]
                results[k]['original']+=int(a)
                results[k]['attainable']+=int(b)
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('panel',type=int,choices=(518,519))
    a=p.parse_args()
    (a.root/f'limit-{a.panel}.json').write_text(json.dumps(estimate(a.root,a.panel),indent=2)+'\n')
