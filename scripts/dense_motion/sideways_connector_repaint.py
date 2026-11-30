"""Match the physical 521M sideways movies while returning only connector paint to the training policy."""
import argparse,json
from functools import partial
from pathlib import Path

import numpy as np

from dense_motion.initial_scale_confirmation import choose,multiscale
from dense_motion.learn_directional_motion import features
from dense_motion.localized_probes import read
from dense_motion.passive_contact_data import coatings,collect
from dense_motion.passive_contact_score import evaluate,load_reader
from dense_motion.passive_proposal_ceiling import outcome
from dense_motion.sideways_contact_transfer import render


def compare(root):
    home=root.parent
    ids=sorted(int(p.name.split('.')[0]) for p in root.glob('521*.pkl.gz'))
    assert len(set(ids))==len(ids)==64
    heads={(s,'mixed_vector'):load_reader(home/'directional-lesson-517/results'/f'{s}-mixed_vector-8000.pt') for s in range(2)}
    scores,data,known,failures,iv=evaluate(root,heads,['mixed_vector'],521,root,input_features=features)
    assert sum(known)==64 and not failures
    limits=np.ones((64,2,2),bool)
    changed=np.zeros((64,2),bool);flipped=np.zeros((64,2,2),bool)
    native=home/'marker-521-selected'
    with np.load(native/'layouts.npz') as z:
        np.testing.assert_array_equal(ids,z['ids'])
        baseline={f'{s}_{q}':z[f'{s}_{q}_mixed_vector'][:,0] for s,q in np.ndindex(2,2)}
    anchor=json.loads((home/'uncertain-repair-confirmation/final.json').read_text())['systems']
    for i,ident in enumerate(ids):
        cell,rem=divmod(ident-521000000,200000);rank=rem//1000
        hold,other=[read(folder/f'{ident}.pkl.gz') for folder in (native,root)]
        assert hold['rows'].keys()==other['rows'].keys()
        for q in (0,1):
            pigment=[coatings(ident,cell,rank,v)[q] for v in (True,False)]
            changed[i,q]=not np.array_equal(*pigment)
            if not changed[i,q]:assert hold['starts'][q]==other['starts'][q]
        for k,r in other['rows'].items():
            s,q=k[:2];old=hold['rows'][k]
            np.testing.assert_array_equal(old['tr'],r['tr'])
            flipped[i,s,q]=other['scale_choices'][s,q][0]!=hold['scale_choices'][s,q][0]
            if not changed[i,q]:
                for field in ('x','direction','anchor','ov','pair','area'):np.testing.assert_array_equal(r[field],old[field])
                assert not flipped[i,s,q]
            if limits[i,s,q]:
                limits[i,s,q]=outcome(r)=='possible'
    stats={};gates=[]
    for s,q in np.ndindex(2,2):
        key=f'{s}_{q}'
        a=baseline[key];b=np.array(data[key+'_mixed_vector'])[:,0]
        assert a.sum()==anchor[key]['original'] and (b<=limits[:,s,q]).all()
        same=~changed[:,q];np.testing.assert_array_equal(a[same],b[same])
        diff=iv(b-a)
        stats[key]=dict(complete=[int(a.sum()),int(b.sum())],paired=diff,possible=[anchor[key]['possible'],int(limits[:,s,q].sum())],
                        scale_flips=int(flipped[:,s,q].sum()),gains=int(((b==1)&(a==0)).sum()),losses=int(((b==0)&(a==1)).sum()))
        if q:gates.append(diff[0]>=6/64 and diff[1]>0)
    return dict(verified=64,changed=changed.sum(0).tolist(),stats=stats,qualifies=bool(all(gates)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--fold',type=int);a=p.parse_args()
    if a.cell is None:
        (a.root/'final.json').write_text(json.dumps(compare(a.root),indent=2)+'\n')
    else:
        lim=json.loads((a.root.parent/'observed-size-marker/locked.json').read_text())['threshold']
        collect(a.root,521,a.cell,a.fold,renderer=render,cap_reserved=True,coat_reserved=False,include_direction=True,
                marker_readout=multiscale,select_marker=partial(choose,limits=lim))
