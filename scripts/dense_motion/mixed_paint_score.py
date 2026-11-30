"""Pair complete forecasts and paint-conditioned physical edge decisions at the layout level."""
import argparse
from itertools import product
from pathlib import Path
import json
import numpy as np
from dense_motion.near_pair_score import draws,describe


def summarize(root,finished,panel=459,terminal_arms=('familiar-8000','varied-8000')):
    stats={};effects={};gates={};archive={};rd=draws(4,16,459101)
    for fitted in ([False,True] if finished else [False]):
        banks=[np.load(root/f'pred-{c}-{int(fitted)}.npz') for c in range(4)]
        def read(k):return np.concatenate([b[k] for b in banks])
        ids=read('ids');assert len(set(ids))==64 and np.all(ids//1000000==panel)
        np.testing.assert_array_equal(archive.setdefault('ids',ids),ids)
        same=read('same');joined=read('joined')
        assert np.all(same.sum(1)==1) and np.all(joined.sum(1)==4)
        for s,t,arm in product((0,1),(0,1),terminal_arms if fitted else ('start',)):
            vals=np.stack([read(f'{s}_{t}_{p}_{arm}') for p in range(4)],1)
            assert vals.shape==(64,4,8,15)
            k=f'{s}_{t}_{arm}'
            for m,obs in [('complete',vals[:,:,:,3].all(2)),('queries',vals[:,:,:,4].mean(2)),
                          ('counts',(vals[:,:,:,1]==vals[:,:,:,2]).mean(2)),('all_counts',(vals[:,:,:,1]==vals[:,:,:,2]).all(2)),
                          ('masks',vals[:,:,:,0].all(2)),('filmed',vals[:,:,:,10].all(2))]:
                for l,arr in [('blue',obs[:,0]),('teal',obs[:,1]),('uniform',obs[:,:2].mean(1)),('mixed',obs[:,2:].mean(1))]:
                    stats[f'{k}_{m}_{l}']=describe(arr,rd)
                change=obs[:,2:].mean(1)-obs[:,:2].mean(1)
                effects[f'{k}_{m}']=describe(change,rd)
                archive[f'{k}_{m}']=obs
                if m=='complete':gates[k]=bool(obs[:,2:].mean()>=.75 and change.mean()>=-.05)
            for share,linked in product((0,1),repeat=2):
                mask=(same[:,None,:]==share)&(joined==linked)
                n=mask.sum((1,2));assert (n>0).all()
                hit=(vals[:,:,:,5:8]*mask[:,None]).sum((2,3))/n[:,None]
                key=f'{k}_edge_same{share}_joined{linked}'
                for l,sl in [('uniform',slice(0,2)),('mixed',slice(2,4))]:
                    stats[key+'_'+l]=describe(hit[:,sl].mean(1),rd)
                effects[key]=describe(hit[:,2:].mean(1)-hit[:,:2].mean(1),rd)
                archive[key]=hit
        for b in banks:b.close()
    tag='final' if finished else 'baseline'
    (root/f'{tag}.json').write_text(json.dumps(dict(systems=stats,effects=effects,gates=gates),indent=2)+'\n')
    np.savez_compressed(root/f'{tag}-layouts.npz',**archive)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--finished',action='store_true')
    a=p.parse_args();summarize(a.root,a.finished)
