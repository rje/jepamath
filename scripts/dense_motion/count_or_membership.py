"""Does cutting the predicted hierarchy at the correct count recover physical membership?"""
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

from dense_motion.group_consistency import correct
from dense_motion.learn_directional_motion import features
from dense_motion.passive_contact_score import load_reader
from dense_motion.passive_proposal_ceiling import outcome
from dense_motion.localized_probes import read


def cut(row,scores):
    # Keep only edges that merge components. Redundant edges cannot change a threshold partition.
    pairs=row['pair'];n=row['n'];k=len(set(row['tr']))
    if k>n:return False,None
    owner=np.arange(n);joins=np.zeros(len(pairs),bool);groups=n
    upper=np.inf if k==n else None
    lower=-np.inf
    for i in np.argsort(-scores,kind='stable'):
        left,right=owner[pairs[i]]
        if left==right:continue
        if groups==k:
            lower=float(scores[i])
            break
        joins[i]=True;owner[owner==left]=right;groups-=1
        if groups==k:upper=float(scores[i])
    if groups!=k or not correct(row,joins):return False,None
    return True,(lower,upper) if lower<upper else None


@torch.inference_mode()
def assess(dest,panel,name,motion='lateral'):
    home=dest.parent
    if name=='uniform':
        weights=home/'selected-contact-lessons/results';arm='mixed_vector'
    else:
        weights=home/'additional-removal-lessons/results';arm=name
    models=[load_reader(weights/f'{s}-{arm}-8000.pt') for s in range(2)]
    if panel==521:
        assert name=='uniform' and motion=='lateral'
        source=home/'marker-521-selected';archive=home/'selected-contact-lessons/selected/layouts.npz';tag='adapted'
        expected=json.loads((home/'selected-contact-lessons/final.json').read_text())['comparisons']
        ceilings={k:v['selected']['possible'] for k,v in expected.items()}
    else:
        study=home/('additional-removal-lessons' if panel==522 else 'order-confirmation-523')
        prefix='removal' if panel==522 else 'order'
        source=home/f'{prefix}-{panel}-{motion}';archive=study/motion/'layouts.npz';tag=name
        expected=json.loads((study/'final.json').read_text())['comparisons']
        ceilings={f'{s}_{q}':expected[f'{motion}_{s}_{q}']['possible'] for s,q in np.ndindex(2,2)}
    sums=defaultdict(lambda:np.zeros(5,int));bins=defaultdict(list);ties=0
    layout_stats=defaultdict(list)
    with np.load(archive) as z:
        ids=z['ids'].copy()
        for j,ident in enumerate(z['ids']):
            path=source/f'{ident}.pkl.gz'
            if not path.exists():
                assert path.with_name(f'{ident}.rejected').exists() and not z['verified'][j]
                for s,q in np.ndindex(2,2):layout_stats[f'{s}_{q}'].append(np.zeros(5,int))
                continue
            rows=read(path)['rows'];flags={};limits={};values=defaultdict(list)
            for (s,q,t,d,w),r in rows.items():
                if not ((r['tr']>=0).all() and np.array_equal(r['tr'],rows[s,1-q,t,d,w]['tr'])):
                    flags[f'{s}_{q}']=np.zeros(4,bool);limits[f'{s}_{q}']=(np.inf,-np.inf)
                    continue
                scores=models[s](torch.from_numpy(features(r))).numpy()
                ties+=int(len(np.unique(scores))<len(scores))
                ac=correct(r,scores>0);good,bounds=cut(r,scores)
                rng=np.random.default_rng([int(ident),s,q,t,d,w])
                chance,_=cut(r,rng.permutation(len(scores)))
                possible=outcome(r)=='possible'
                assert not ac or (good and bounds is not None and bounds[0]<=0<bounds[1])
                assert not (good or chance) or possible
                key=f'{s}_{q}'
                flags[key]=flags.get(key,np.ones(4,bool)) & [ac,good,chance,possible]
                lo,hi=limits.get(key,(-np.inf,np.inf))
                limits[key]=(max(lo,bounds[0]),min(hi,bounds[1])) if bounds is not None else (np.inf,-np.inf)
                if len(r['tr'])==4 and len(set(r['tr'])) in (2,3):
                    values[key,len(set(r['tr']))].append([ac,good,chance,possible])
            for key,(ac,good,chance,possible) in flags.items():
                assert ac==z[f'{key}_{tag}'][j,0]
                lo,hi=limits[key];shared=lo<hi
                assert ac<=shared<=good<=possible
                bits=np.array([ac,shared,good,chance,possible],int)
                sums[key]+=bits;layout_stats[key].append(bits)
            for key,v in values.items():bins[key].append(np.mean(v,axis=0))
    stats={}
    for key,v in sums.items():
        assert v[-1]==ceilings[key]
        stats[key]=dict(zip(('original','layout_cutoff','true_count','random_true_count','possible'),map(int,v)))
        stats[key]['four_parts']={str(k):np.mean(bins[key,k],axis=0).tolist() for k in (2,3)}
    tests=[v for key,v in stats.items() if key.endswith('_1')]
    qualifies=all(2*(v['true_count']-v['original'])>=v['possible']-v['original'] and all(a[1]>a[2] for a in v['four_parts'].values()) for v in tests)
    np.savez_compressed(dest/f'{panel}-{motion}-{name}.npz',ids=ids,**{k:np.array(v) for k,v in layout_stats.items()})
    return dict(panel=panel,arm=name,stats=stats,queries_with_ties=ties,qualifies=qualifies)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dest',type=Path);p.add_argument('panel',type=int);p.add_argument('arm')
    a=p.parse_args();(a.dest/f'{a.panel}-{a.arm}.json').write_text(json.dumps(assess(a.dest,a.panel,a.arm),indent=2)+'\n')
