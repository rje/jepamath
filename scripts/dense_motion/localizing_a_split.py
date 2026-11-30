"""Score whether the right physical part relations change when a group splits."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.group_consistency import correct
from dense_motion.learn_directional_motion import features
from dense_motion.local_data_scaling import paths
from dense_motion.local_data_scaling_score import NAMES
from dense_motion.localized_probes import read
from dense_motion.neighbor_context import MOTIONS, Reader, adjacency
from dense_motion.one_object_difference import refinements
from dense_motion.passive_contact_score import load_reader
from dense_motion.two_weak_probes import components

METRICS = ('count_delta', 'both_counts', 'both_memberships', 'exact_split', 'shuffled_count_delta', 'shuffled_exact_split')


def predictions(row, edge):
    count, groups = components(row['n'], row['pair'][edge])
    exists = (row['anchor'] >= 0).all()
    hit = np.zeros((len(row['tr']), len(row['tr'])), dtype=bool)
    if exists:
        hit = (groups[row['anchor'], None] == groups) @ row['ov'] >= .5 * row['area']
    return count, hit.astype(np.int8), exists, correct(row, edge)


def metrics(pred, target, ref, i, j):
    count, hit, exists, whole = map(np.asarray, zip(*pred))
    signed = hit[None, :] - hit[:, None]
    truth_delta = ref[j] - ref[i]
    possible = exists[:,None] & exists[None,:] & (count[None,:]-count[:,None] == 1)
    delta = count[j]-count[i] == 1
    loc = possible[i,j] & (signed[i,j] == truth_delta).all(axis=(1,2))
    count_ok = (count[i] == target[i]) & (count[j] == target[j])
    member = whole[i] & whole[j]
    assert np.all(~member | (count_ok & loc)) and np.all(~loc | delta)
    denom = len(count) * (len(count)-1)
    # Equal probability for each ordered pair of distinct assignments to a contrast.
    shuffle = (count[None,:]-count[:,None] == 1).sum()/denom
    expected = (possible[None,:,:] & (signed[None,:,:] == truth_delta[:,None,None]).all(axis=(-1,-2))).sum((1,2))/denom
    return np.array([delta.mean(),count_ok.mean(),member.mean(),loc.mean(),shuffle,expected.mean()])


def models(home, panel):
    loaded = []
    for seed in (0,1):
        wide=load_reader(home/'additional-removal-lessons/results'/f'{seed}-extra-8000.pt')
        local=[]
        if panel in (512,532):
            for arm in NAMES[1:]:
                ck=torch.load(home/'local-data-scaling/results'/f'{seed}-{arm}.pt',map_location='cpu',weights_only=True)
                net=Reader(len(ck['center']),False);net.load_state_dict(ck);local.append(net.eval())
        loaded.append((wide,local))
    return loaded


@torch.inference_mode()
def assess(root,panel):
    home=root.parent;heads=models(home,panel)
    n=96 if panel==512 else 64
    names=NAMES if panel in (512,532) else ('wider',)
    values=np.zeros((n,2,2,2,len(names),len(METRICS)),float)
    verified=[0,0]
    for m,motion in enumerate(MOTIONS):
        folder=paths(home,panel,motion) if panel in (512,532) else home/f'{"removal" if panel==522 else "order"}-{panel}-{motion}'
        for k in range(n):
            cell,rank=divmod(k,n//4);f=folder/f'{panel*1000000+cell*200000+rank*1000}.pkl.gz'
            if not f.exists():
                assert f.with_name(f.name.split('.')[0]+'.rejected').exists()
                continue
            rows=read(f)['rows']
            worlds=sorted({key[-1] for key in rows})
            truth=np.stack([rows[0,0,0,0,w]['tr'] for w in worlds])
            if np.any(truth<0) or not all(np.array_equal(v['tr'],truth[w]) for (*_,w),v in rows.items()):continue
            verified[m]+=1
            counts=np.array([len(set(v)) for v in truth])
            ref=(truth[:,:,None]==truth[:,None,:]).astype(np.int8)
            i,j=np.array(refinements(truth)).T
            for s,q,t,d in np.ndindex(2,2,2,2):
                store=[[] for _ in names]
                wide,locals_=heads[s]
                for w in worlds:
                    row=rows[s,q,t,d,w]
                    x=torch.from_numpy(features(row))
                    guesses=[wide(x)]
                    if locals_:
                        adj=torch.tensor(adjacency(row['pair'])[None],dtype=x.dtype)
                        guesses.extend(net(x[None],adj)[0] for net in locals_)
                    for a,logits in enumerate(guesses):
                        store[a].append(predictions(row,logits.numpy()>0))
                for a,obs in enumerate(store):values[k,m,s,q,a]+=metrics(obs,counts,ref,i,j)/4
    rng=np.random.default_rng(panel)
    boot=rng.integers(n,size=(10000,n))
    data={}
    for m,s,q in np.ndindex(2,2,2):
        cell=values[:,m,s,q]
        summary=dict(means=cell.mean(0).tolist())
        def effect(v):
            return [float(v.mean()),*np.quantile(v[boot].mean(1),[.025,.975]).tolist()]
        summary['localization_over_shuffle']=[effect(a[:,3]-a[:,5]) for a in cell.transpose(1,0,2)]
        if len(names)>1:
            summary['more_layouts_8k']=effect(cell[:,3,3]-cell[:,1,3])
            summary['more_layouts_24k']=effect(cell[:,4,3]-cell[:,2,3])
        data[f'{MOTIONS[m]}_{s}_{q}']=summary
        if panel in (522,523):
            previous=json.loads((home/'one-object-difference'/f'{panel}.json').read_text())
            np.testing.assert_allclose(cell[:,0].mean(0)[[0,1,2,4]],previous['results'][f'{MOTIONS[m]}_{s}_{q}_0']['means'],atol=1e-10)
    np.savez_compressed(root/f'{panel}-layouts.npz',values=values)
    (root/f'{panel}.json').write_text(json.dumps(dict(panel=panel,layouts=n,verified=verified,readers=names,metrics=METRICS,systems=data),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('panel',type=int,choices=(512,522,523,532))
    args=p.parse_args();assess(args.root,args.panel)
