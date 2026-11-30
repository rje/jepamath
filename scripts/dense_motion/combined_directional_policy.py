"""Cross training layout volume with the starting-image marker choice on the fixed 520M test."""
import argparse,json
from pathlib import Path
import numpy as np
from dense_motion.passive_contact_score import evaluate,load_reader
from dense_motion.learn_directional_motion import features


def assess(root):
    root.mkdir(exist_ok=True);home=root.parent;scale=home/'directional-scale-519';marker=home/'scale-selection-520'
    reference=json.loads((marker/'final.json').read_text())
    names=('small8','large8','small24','large24');models={}
    for s in (0,1):
        models[s,'small8']=load_reader(home/'directional-lesson-517/results'/f'{s}-mixed_vector-8000.pt')
        for name,n,k in [('large8',288,8000),('small24',96,24000),('large24',288,24000)]:
            models[s,name]=load_reader(scale/'results'/f'{s}-{n}-{k}.pt')
    values={};systems={};ids=None
    for a in ('native','selected'):
        dest=root/a;dest.mkdir(exist_ok=True)
        src=home/f'marker-520-{a}';scores,data,known,failed,iv=evaluate(src,models,names,520,dest,input_features=features)
        with np.load(dest/'layouts.npz') as z:order=np.argsort(z['ids']);current=z['ids'][order]
        if ids is not None:np.testing.assert_array_equal(ids,current)
        ids=current;values[a]={k:np.array(v)[order,0] for k,v in data.items()}
        with np.load(src/'layouts.npz') as z:
            order=np.argsort(z['ids']);np.testing.assert_array_equal(ids,z['ids'][order])
            for s,q in np.ndindex(2,2):
                np.testing.assert_array_equal(values[a][f'{s}_{q}_small8'],z[f'{s}_{q}_mixed_vector'][order,0])
        systems[a]=dict(verified=sum(known),failed=[p.stem for p in failed],systems=scores)
    from dense_motion.localized_probes import read
    unchanged=np.zeros((64,2,2),bool)
    for j,i in enumerate(ids):
        f=home/'marker-520-selected'/f'{i}.pkl.gz'
        if f.exists():
            choices=read(f)['scale_choices']
            for s,q in np.ndindex(2,2):unchanged[j,s,q]=not choices[s,q][0]
    for s,q in np.ndindex(2,2):
        same=unchanged[:,s,q]
        for name in names:
            key=f'{s}_{q}_{name}'
            np.testing.assert_array_equal(values['native'][key][same],values['selected'][key][same])
    comp={};practical=True;absolute=True
    for s,q in np.ndindex(2,2):
        k=f'{s}_{q}_';base=values['native'][k+'small8'];top=values['selected'][k+'large8']
        ns=values['native'][k+'large8'];sm=values['selected'][k+'small8']
        d=iv(top-base);comp[f'{s}_{q}']=dict(joint=d,volume_native=iv(ns-base),volume_selected=iv(top-sm),
            marker_small=iv(sm-base),marker_large=iv(top-ns),interaction=iv((top-ns)-(sm-base)))
        if q:practical&=d[0]>=6/64 and d[1]>0
        else:practical&=d[0]>=-3/64
        absolute&=top.sum()>=48
    verified=all(r['verified']>=61 for r in systems.values()) and reference['matched']>=61
    (root/'final.json').write_text(json.dumps(dict(results=systems,comparisons=comp,practical=bool(verified and practical),absolute=bool(verified and absolute)),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();assess(a.root)
