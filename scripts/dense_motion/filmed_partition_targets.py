"""Ask when partial filmed pair evidence uniquely specifies an observed region partition."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from dense_motion.group_consistency import correct
from dense_motion.learn_directional_motion import features
from dense_motion.local_data_scaling import paths,PANELS
from dense_motion.localized_probes import read
from dense_motion.neighbor_context import Reader,adjacency,MOTIONS
from dense_motion.passive_proposal_ceiling import candidates,outcome


@lru_cache(maxsize=1024)
def assignments(n,pairs):
    pos=np.asarray(pairs,dtype=int).reshape(-1,2)
    rows=[]
    for k in range(1,n+1):
        groups,connected=candidates(n,k,pairs)
        rows.extend(groups[connected])
    if n==0:return np.empty((1,0),bool)
    groups=np.stack(rows)
    bits=groups[:,pos[:,0]]==groups[:,pos[:,1]]
    assert len(np.unique(bits,axis=0))==len(bits)
    return bits


def consistent(n,pairs,label):
    options=assignments(n,tuple(map(tuple,pairs.tolist())))
    finite=np.isfinite(label)
    allowed=(options[:,finite]==(label[None,finite]==0)).all(1)
    return options,allowed,finite


@torch.inference_mode()
def scan(root,panel,motion):
    source=root.parent/'local-data-scaling'
    heads=[]
    for s in (0,1):
        ck=torch.load(source/'results'/f'{s}-576-24000.pt',map_location='cpu',weights_only=True)
        net=Reader(len(ck['center']),False);net.load_state_dict(ck);heads.append(net.eval())
    flags=np.zeros((96,2,2,3),bool);counts=np.zeros((2,2,9),int)
    for i in range(96):
        cell,rank=divmod(i,24);ident=panel*1000000+cell*200000+rank*1000
        f=paths(root.parent,panel,motion)/f'{ident}.pkl.gz'
        if not f.exists():
            assert f.with_name(f'{ident}.rejected').exists()
            continue
        rows=read(f)['rows']
        if any((r['tr']<0).any() or not np.array_equal(r['tr'],rows[s,1-q,t,d,w]['tr']) for (s,q,t,d,w),r in rows.items()):continue
        flags[i]=True
        for (s,q,t,d,w),r in rows.items():
            x=torch.from_numpy(features(r))[None];adj=torch.tensor(adjacency(r['pair'])[None],dtype=x.dtype)
            ordinary=correct(r,(heads[s](x,adj)[0].numpy()>0))
            possible=outcome(r)=='possible'
            options,match,finite=consistent(r['n'],r['pair'],r['y'])
            k=match.sum();unique=bool(finite.any() and k==1)
            repaired=correct(r,options[match][0]) if unique else ordinary
            assert not (ordinary or repaired) or possible
            counts[s,q]+=[1,not finite.any(),finite.any() and k==0,unique,finite.any() and k>1,
                          unique and repaired,unique and possible,unique and possible and repaired,not ordinary and repaired]
            flags[i,s,q]&=[ordinary,repaired,possible]
    return flags,counts


def audit(root):
    training=[];support=[]
    with ProcessPoolExecutor(7) as pool:
        work={(p,m):pool.submit(scan,root,p,m) for p in (*PANELS,512) for m in MOTIONS}
        for p in (*PANELS,512):
            results=[work[p,m].result() for m in MOTIONS]
            flags=np.stack([v[0] for v in results],axis=1);counts=np.stack([v[1] for v in results])
            source=root.parent/'local-data-scaling'
            with np.load(source/f'{p}-layouts.npz') as old:np.testing.assert_array_equal(flags[...,0],old['complete'][...,4])
            with np.load(source/f'{p}-ceiling.npz') as old:np.testing.assert_array_equal(flags[...,2],old['possible'])
            assert (counts[...,1:5].sum(-1)==counts[...,0]).all()
            r=dict(flags=['ordinary','unique_filmed_partition','region_ceiling'],axes=['motion','seed','paint','measure'],
                   query_columns=['all','no_labels','incompatible','unique','ambiguous','unique_correct','unique_possible','unique_possible_correct','repaired_queries'],
                   queries=counts.tolist(),layouts=flags.sum(0).tolist(),layout_gains=(~flags[...,0]&flags[...,1]).sum(0).tolist(),
                   layout_losses=(flags[...,0]&~flags[...,1]).sum(0).tolist())
            (root/f'{p}.json').write_text(json.dumps(r,indent=2)+'\n')
            np.savez_compressed(root/f'{p}-layouts.npz',flags=flags)
            if p in PANELS:
                training.append(flags[:,1,:,1,1].astype(int)-flags[:,1,:,1,0]);support.append(counts.sum((0,2)))
    rng=np.random.default_rng(548)
    draws=np.stack([d[rng.integers(96,size=(10000,96))].sum(1) for d in training]).mean(0)
    pooled=np.sum(support,axis=0)
    rate=pooled[:,3]/(pooled[:,0]-pooled[:,1])
    valid=np.divide(pooled[:,7],pooled[:,6],out=np.zeros(2),where=pooled[:,6]>0)
    gain=np.sum(training,axis=1).mean(0);ci=np.quantile(draws,[.025,.975],axis=0).T
    gate=np.all(rate>=.80) and np.all(valid>=.97) and np.all(gain>=6) and np.all(ci[:,0]>0)
    z=dict(qualifies=bool(gate),unique_fraction=rate.tolist(),physical_accuracy_all_unique=(pooled[:,5]/pooled[:,3]).tolist(),
           physical_accuracy_representable_unique=valid.tolist(),mean_layout_gain=gain.tolist(),intervals=ci.tolist())
    (root/'summary.json').write_text(json.dumps(z,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();audit(a.root)
