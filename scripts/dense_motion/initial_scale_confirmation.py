"""Confirm a frozen start-image marker-scale decision on independent lateral movies."""
import argparse,json
from functools import partial
from pathlib import Path
import numpy as np
import torch
from dense_motion.passive_contact_data import collect,read
from dense_motion.passive_proposal_ceiling import outcome
from dense_motion.learn_directional_motion import frozen_readers,features
from dense_motion.passive_contact_score import evaluate
from dense_motion.motion_evidence_held import locations,changed_masks
from dense_motion.marker_scale_pilot import multiscale
from dense_motion.sideways_contact_transfer import render


def choose(mark,cut,frame,empty,keep,s,limits):
    heat=mark(frame[None])[0,0].sigmoid().numpy()
    masks=changed_masks(frame.numpy(),empty,keep,locations(heat,keep,'centroid',cut))
    area=float(np.median(masks.sum((1,2)))) if len(masks) else 0.
    return bool(area<=limits[s]),area


def assess(root):
    home=root.parent;lesson=home/'directional-lesson-517'
    nets=frozen_readers(lesson,lesson/'results');arms=['mixed_vector','calibrated']
    stats={};values={};lookup={};matched=0;fully_verified={}
    for a in ('native','selected'):
        folder=home/f'marker-520-{a}'
        scores,data,known,failed,iv=evaluate(folder,nets,arms,520,folder,input_features=features)
        with np.load(folder/'layouts.npz') as z:order=np.argsort(z['ids']);ids=z['ids'][order]
        stats[a]=dict(verified=sum(known),failed=[p.stem for p in failed],systems=scores)
        fully_verified[a]=sum(known)>=61
        values[a]={k:np.array(v)[order,0] for k,v in data.items()}
        for j,ident in enumerate(ids):
            file=folder/f'{ident}.pkl.gz';ok=np.ones((2,2),bool)
            if not file.exists():
                ok[:]=False
            else:
                one=read(file)
                if a=='selected':
                    other=read(home/'marker-520-native'/file.name)
                    assert one['starts']==other['starts'] and one['rows'].keys()==other['rows'].keys()
                    matched+=1
                for k,r in one['rows'].items():
                    s,q=k[:2]
                    if ok[s,q]:ok[s,q]=(r['tr']>=0).all() and outcome(r)=='possible'
                    if a=='selected':
                        old=other['rows'][k];np.testing.assert_array_equal(old['tr'],r['tr'])
                        if not one['scale_choices'][s,q][0]:
                            for key in ('x','direction','pair','anchor','ov'):np.testing.assert_array_equal(old[key],r[key])
                if a=='selected':lookup[int(ident)]=one['scale_choices']
            for s,q in np.ndindex(2,2):
                key=f'{s}_{q}_limit'
                values[a].setdefault(key,np.zeros(64))[j]=ok[s,q]
        if a=='native':base_ids=ids.copy()
        else:np.testing.assert_array_equal(base_ids,ids)
    cell,rem=np.divmod(ids-520000000,200000);large=(rem//2000+cell)%2;comp={};practical=all(fully_verified.values());strong=True;pg=[]
    for s,q in np.ndindex(2,2):
        k=f'{s}_{q}_';pred=[values[a][k+'mixed_vector'] for a in ('native','selected')]
        ceiling=[values[a][k+'limit'] for a in ('native','selected')]
        assert all((p<=c).all() for p,c in zip(pred,ceiling))
        d=iv(pred[1]-pred[0]);dc=iv(ceiling[1]-ceiling[0]);chosen=np.array([lookup[int(i)][s,q][0] if int(i) in lookup else False for i in ids])
        comp[f'{s}_{q}']=dict(delta=d,proposal_delta=dc,complete=[int(p.sum()) for p in pred],possible=[int(v.sum()) for v in ceiling],
            by_size={str(j):[int(v[large==j].sum()) for v in (*pred,*ceiling,chosen)] for j in (0,1)})
        if q:practical&=dc[0]>0 and d[0]>=0;strong&=d[1]>0;pg.append(d[0])
        else:practical&=d[0]>=-3/64
    practical=bool(practical and max(pg)>=4/64)
    (root/'final.json').write_text(json.dumps(dict(results=stats,paired=comp,matched=matched,practical=practical,replicated_improvement=bool(practical and strong)),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--arm');p.add_argument('--cell',type=int);p.add_argument('--fold',type=int);a=p.parse_args()
    if a.arm:
        folder=a.root.parent/f'marker-520-{a.arm}';folder.mkdir(exist_ok=True)
        limits=json.loads((a.root.parent/'observed-size-marker/locked.json').read_text())['threshold']
        selected=a.arm=='selected'
        collect(folder,520,a.cell,a.fold,renderer=render,include_direction=True,marker_readout=multiscale if selected else None,
                select_marker=partial(choose,limits=limits) if selected else None)
    else:assess(a.root)
