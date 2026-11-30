"""Measure the effect of symmetrizing frozen center probabilities in image coordinates."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from dense_motion.passive_contact_data import collect
from dense_motion.passive_contact_score import load_reader,evaluate
from dense_motion.passive_proposal_ceiling import outcome
from dense_motion.localized_probes import read
from collections import Counter


@torch.inference_mode()
def reflected(net,frames):
    total=net(frames)[:,0].sigmoid()
    for axes in [(1,),(2,),(1,2)]:
        total+=net(frames.flip(axes))[:,0].sigmoid().flip(axes)
    return (total*.25).numpy()


def score(root):
    cut=json.loads((root.parent/'passive-join-threshold/thresholds.json').read_text())['logits']
    assert cut==[2.,1.]
    models={}
    for s in (0,1):
        net=load_reader(root.parent/'passive-scale-513/results'/f'{s}-288-8000.pt')
        models[s,'original']=net
        models[s,'calibrated']=lambda x,net=net,cut=cut[s]:net(x)-cut
    results={};raw={};causes={};reference=None
    for a in ('base','reflect'):
        arm=root.parent/f'{root.name}-{a}'
        st,data,known,failed,iv=evaluate(arm,models,('original','calibrated'),516,arm)
        with np.load(arm/'layouts.npz') as z:ids=z['ids'].copy()
        if reference is not None:
            np.testing.assert_array_equal(reference,ids)
            assert known==results['base']['known']
        reference=ids
        possible={f'{s}_{q}':[] for s,q in np.ndindex(2,2)}
        cc={k:Counter() for k in possible}
        for ident in ids:
            file=arm/f'{ident}.pkl.gz'
            if not file.exists():
                for key in possible:possible[key].append(False)
                continue
            film=read(file);rows=film['rows'];ok={key:True for key in possible}
            if a=='reflect':
                other=read(root.parent/f'{root.name}-base'/file.name)
                assert film['starts']==other['starts'] and rows.keys()==other['rows'].keys()
                for key in rows:np.testing.assert_array_equal(rows[key]['tr'],other['rows'][key]['tr'])
            for (s,q,t,d,w),r in rows.items():
                reason=outcome(r) if (r['tr']>=0).all() else 'unverified';k=f'{s}_{q}'
                cc[k][reason]+=1;ok[k]&=reason=='possible'
            for key in possible:possible[key].append(ok[key])
        raw[a]={k:np.asarray(v)[:,0] for k,v in data.items()}
        for k,v in possible.items():
            assert all(np.all(raw[a][k+'_'+name]<=np.array(v)) for name in ('original','calibrated','observed_lift'))
            raw[a][k+'_possible']=np.array(v,float)
        results[a]=dict(known=known,failed=[p.stem for p in failed],systems=st,
                        possible={k:sum(v) for k,v in possible.items()})
        causes[a]=cc
    comp={k:iv(raw['reflect'][k]-v) for k,v in raw['base'].items()}
    (root/'final.json').write_text(json.dumps(dict(results=results,contrasts=comp,proposal_causes=causes),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--arm',choices=['base','reflect']);p.add_argument('--cell',type=int);p.add_argument('--fold',type=int)
    a=p.parse_args()
    if a.arm:
        folder=a.root.parent/f'{a.root.name}-{a.arm}';folder.mkdir(parents=True,exist_ok=True)
        collect(folder,516,a.cell,a.fold,marker_readout=reflected if a.arm=='reflect' else None)
    else:score(a.root)
