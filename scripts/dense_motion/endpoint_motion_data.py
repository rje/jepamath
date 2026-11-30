"""Align measured two-cap trajectories with the already archived 468M physical-pair curriculum."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.direction_practice_data import paints, endpoints, build_chain, REGIMES, networks
from dense_motion.four_cap_transfer import observed_pairs,batch_scores


def records(z,det,mot):
    for w,(_,pairs,raw,_,y,_,masks) in enumerate(observed_pairs(z,det,return_masks=True)):
        table={}
        if pairs:
            caps=z['cap_masks'][w]
            overlap=(masks[:,None]&caps).sum((2,3))
            valid=(2*overlap>=masks.sum((1,2))[:,None]) & (2*overlap>=caps.sum((1,2)))
            owners=np.where(valid.sum(1)==1,valid.argmax(1),-1)
            scores=batch_scores(mot,np.asarray(raw))
            for i,(a,b) in enumerate(pairs):
                u,v=sorted((int(owners[a]),int(owners[b])))
                if u<0 or u==v or not np.isfinite(y[i]):continue
                key=(u,v)
                geometry=raw[i][:5,:2,:2]
                available=raw[i][:5,:2,2].all(1)
                table[key]=None if key in table else (geometry,available,y[i],scores[i])
        yield {k:v for k,v in table.items() if v is not None}


@torch.inference_mode()
def collect(root,c):
    refdir=root.parent/'direction-balanced-practice/train'
    ids=json.loads((refdir/f'audit-{c}.json').read_text())['ids']
    old=[np.load(refdir/f'{c}-{s}.npz') for s in (0,1)]
    systems=[networks(root.parent/'mixed-paint-lesson',s,False) for s in (0,1)]
    geom=[[] for _ in systems];offset=[0,0]
    # Decompress the existing arrays once outside the candidate loop.
    saved=[{k:b[k] for k in ('key','x','y')} for b in old]
    for rank,ident in enumerate(ids):
        rng=np.random.default_rng(468913+100*c+rank);scale,strength=rng.uniform(.75,1.25),rng.uniform(.35,1)
        _,patterns=paints(c+37,rank);paint=(None,patterns[rank%2],patterns[2+rank%2])[(rank+c)%3]
        shape=('straight','bend')[(rank//3+c)%2]
        for g,(touch,nudge) in enumerate(REGIMES[:3]):
            scenes=endpoints(build_chain(ident,c,rank,scale,touch,4,graph=shape,nudge=nudge,nudge_scale=strength,
                                         paint_override=paint,cap_evidence=True,track_evidence=True,end_departures=True))
            for s,(det,mot,_) in enumerate(systems):
                prior=saved[s]
                for w,(left,right) in enumerate(zip(*(records(z,det,mot) for z in scenes),strict=True)):
                    for key in sorted(left.keys()&right.keys()):
                        j=offset[s]
                        assert tuple(prior['key'][j])==(ident,g,w,*key)
                        pair=[]
                        for d,value in enumerate((left[key],right[key])):
                            pos,vis,label,score=value;arch=prior['x'][j,d]
                            np.testing.assert_array_equal(vis,arch[1:6])
                            assert label==prior['y'][j] and np.max(abs(pos[0].mean(0)))<1e-5
                            frozen=np.clip(np.log(np.clip(score,1e-6,1-1e-6)/(1-np.clip(score,1e-6,1-1e-6))),-12,12)/4
                            assert np.isclose(frozen,arch[0],atol=.0001)
                            pair.append(pos)
                        geom[s].append(pair);offset[s]+=1
        print(c,rank,ident,flush=True)
    for s in (0,1):
        assert offset[s]==len(saved[s]['key'])
        np.savez_compressed(root/f'{c}-{s}.npz',ids=ids,geometry=np.asarray(geom[s]),key=saved[s]['key'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('cell',type=int)
    a=p.parse_args();collect(a.root,a.cell)
