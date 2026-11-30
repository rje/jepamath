"""Measure strong versus weak sideways observation with matched movies and teaching-independent weights."""
import argparse,json
from functools import partial
from pathlib import Path

import numpy as np

from dense_motion.initial_scale_confirmation import choose,multiscale
from dense_motion.learn_directional_motion import features
from dense_motion.localized_probes import read
from dense_motion.passive_contact_data import coatings,collect,settings
from dense_motion.passive_contact_score import evaluate,load_reader
from dense_motion.passive_proposal_ceiling import outcome
from dense_motion.sideways_contact_transfer import render


def verify_cell(root,c):
    home=root.parent;records=[]
    for rank in range(16):
        ident=521000000+c*200000+rank*1000;n=3+(rank//4+c)%2
        file=f'{ident}.pkl.gz'
        if not (root/file).exists():
            assert (root/f'{ident}.rejected').exists()
            continue
        weak,strong=[read(folder/file) for folder in (home/'marker-521-selected',root)]
        assert weak['starts']==strong['starts'] and weak['scale_choices']==strong['scale_choices']
        for k,r in strong['rows'].items():
            np.testing.assert_array_equal(r['tr'],weak['rows'][k]['tr'])
            if k[3]==0:
                for field in ('pair','n','area','anchor','ov'):
                    np.testing.assert_array_equal(r[field],weak['rows'][k][field])
        for q,coat in enumerate(coatings(ident,c,rank,True)):
            for t in (0,1):
                args=(ident,c,rank,n,settings(101+c,rank,n,True),coat)
                a,b=[render(*args,sign=t,strength=v)['movies'] for v in (.48,1.)]
                np.testing.assert_array_equal(a[:,:3],b[:,:3])
                np.testing.assert_array_equal(a[0],b[0])
        records.append(ident)
    (root/f'checked-{c}.json').write_text(json.dumps(records)+'\n')


def assess(root):
    home=root.parent;weak=home/'marker-521-selected'
    checked=set(sum([json.loads((root/f'checked-{c}.json').read_text()) for c in range(4)],[]))
    heads={(s,'mixed_vector'):load_reader(home/'directional-lesson-517/results'/f'{s}-mixed_vector-8000.pt') for s in range(2)}
    _,_,known,failed,iv=evaluate(root,heads,['mixed_vector'],521,root,input_features=features)
    anchor=json.loads((home/'uncertain-repair-confirmation/final.json').read_text())['systems']
    limits=np.zeros((64,2,2),bool)
    stats={};gates=[]
    with np.load(weak/'layouts.npz') as a,np.load(root/'layouts.npz') as b:
        ia=np.argsort(a['ids']);ib=np.argsort(b['ids']);ids=a['ids'][ia]
        np.testing.assert_array_equal(ids,b['ids'][ib]);assert len(checked)==64-len(failed)
        for j,ident in enumerate(ids):
            if int(ident) in checked:
                limits[j]=True
                for (s,q,t,d,w),r in read(root/f'{ident}.pkl.gz')['rows'].items():
                    if limits[j,s,q]:limits[j,s,q]=(r['tr']>=0).all() and outcome(r)=='possible'
        for s,q in np.ndindex(2,2):
            k=f'{s}_{q}';tag=k+'_mixed_vector'
            first=a[tag][ia];second=b[tag][ib]
            old,new=first[:,0],second[:,0]
            assert old.sum()==anchor[k]['original'] and (new<=limits[:,s,q]).all()
            delta=iv(new-old)
            stats[k]=dict(complete=[int(old.sum()),int(new.sum())],paired=delta,gains=int(((new==1)&(old==0)).sum()),losses=int(((new==0)&(old==1)).sum()),
                          possible=[anchor[k]['possible'],int(limits[:,s,q].sum())],per_query_end=[first[:,4:6].mean(0).tolist(),second[:,4:6].mean(0).tolist()])
            if q:gates.append(delta[0]>=6/64 and delta[1]>0)
    return dict(checked=len(checked),verified=sum(known),failed=[p.stem for p in failed],systems=stats,qualifies=bool(all(gates) and sum(known)>=61))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--fold',type=int)
    a=p.parse_args()
    if a.cell is None:
        (a.root/'final.json').write_text(json.dumps(assess(a.root),indent=2)+'\n')
    elif a.fold is None:
        verify_cell(a.root,a.cell)
    else:
        limits=json.loads((a.root.parent/'observed-size-marker/locked.json').read_text())['threshold']
        collect(a.root,521,a.cell,a.fold,renderer=partial(render,strength=1.),include_direction=True,
                marker_readout=multiscale,select_marker=partial(choose,limits=limits))
