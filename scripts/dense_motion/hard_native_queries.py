"""Which errors would per-layout hard-example mining actually select?"""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch

from dense_motion.group_consistency import correct
from dense_motion.learn_directional_motion import features
from dense_motion.local_data_scaling import PANELS,paths
from dense_motion.localized_probes import read
from dense_motion.neighbor_context import Reader,MOTIONS,adjacency
from dense_motion.passive_proposal_ceiling import outcome


def probabilities(loss):
    size=len(loss)
    rank,count=np.unique(loss,return_inverse=True,return_counts=True)[1:]
    end=np.cumsum(count)/size;start=np.r_[0.,end[:-1]]
    weights=((end**4-start**4)/count)[rank]
    np.testing.assert_allclose(weights.sum(),1.)
    return weights


@torch.inference_mode()
def inspect(root,panel,motion):
    nets=[]
    for s in (0,1):
        ck=torch.load(root.parent/'local-data-scaling/results'/f'{s}-576-24000.pt',weights_only=True,map_location='cpu')
        net=Reader(len(ck['center']),False);net.load_state_dict(ck);nets.append(net.eval())
    cells=np.full((96,2,2,3),np.nan);support=np.zeros((96,2),bool);total=np.zeros((2,2),int)
    for i in range(96):
        cell,rank=divmod(i,24);ident=panel*1000000+cell*200000+rank*1000
        f=paths(root.parent,panel,motion)/f'{ident}.pkl.gz'
        if not f.exists():
            assert f.with_name(f'{ident}.rejected').exists()
            continue
        rows=read(f)['rows']
        if any((r['tr']<0).any() or not np.array_equal(r['tr'],rows[s,1-q,t,d,w]['tr']) for (s,q,t,d,w),r in rows.items()):continue
        by=[[],[]]
        for (s,q,t,d,w),r in rows.items():
            valid=np.isfinite(r['y']);total[s,0]+=1
            if not valid.any():continue
            total[s,1]+=1
            x=torch.from_numpy(features(r))[None];adj=torch.from_numpy(adjacency(r['pair'])).float()[None]
            logit=nets[s](x,adj)[0].numpy()
            truth=1-r['y'][valid]
            loss=np.mean(np.logaddexp(0.,logit[valid])-truth*logit[valid])
            cls=0 if correct(r,logit>0) else 1 if outcome(r)=='possible' else 2
            by[s].append((loss,cls))
        for s,observed in enumerate(by):
            if not observed:continue
            v=np.asarray(observed)
            labels=np.eye(3)[v[:,1].astype(int)];support[i,s]=bool(labels[:,1].any())
            cells[i,s]=[labels.mean(0),probabilities(v[:,0])@labels]
    return cells,support,total


def audit(root):
    samples=[];supported=[]
    with ProcessPoolExecutor(8) as workers:
        futures={(p,m):workers.submit(inspect,root,p,m) for p in (*PANELS,512) for m in MOTIONS}
        for p in (*PANELS,512):
            out=[futures[p,m].result() for m in MOTIONS]
            cells=np.stack([v[0] for v in out],axis=1);s=np.stack([v[1] for v in out],axis=1)
            q=np.stack([v[2] for v in out])
            np.savez_compressed(root/f'{p}-layouts.npz',cells=cells,supported=s)
            results=dict(classes=['correct','wrong_but_possible','impossible'],motions=MOTIONS,
                         methods=['uniform','maximum_of_four'],axes=['motion','seed','method','class'],
                         means=np.nanmean(cells,axis=0).tolist(),eligible_layouts=np.isfinite(cells[:,:,:,0,0]).sum(0).tolist(),query_counts_total_eligible=q.tolist(),layouts_with_correctable=s.any(1).sum(0).tolist())
            (root/f'{p}.json').write_text(json.dumps(results,indent=2)+'\n')
            if p in PANELS:
                samples.append(cells);supported.append(s.any(1))
    sample=np.stack(samples)
    diff=sample[:,:,:,:,1]-sample[:,:,:,:,0]
    rng=np.random.default_rng(542)
    boot=np.stack([np.nanmean(v[rng.integers(96,size=(10000,96))],axis=1).mean(1) for v in diff]).mean(0)
    normalized=np.nanmean(sample,axis=1).mean((0,1))
    np.testing.assert_allclose(normalized.sum(-1),1.)
    mean=normalized[:,1]-normalized[:,0];lo,hi=np.quantile(boot,[.025,.975],axis=0)
    layouts=np.concatenate(supported).sum(0)
    gate=bool(np.all(layouts>=35) and np.all(mean[:,1]>=.05) and np.all(lo[:,1]>0) and np.all(mean[:,1]>=mean[:,2]))
    result=dict(qualifies=gate,classes=['correct','wrong_but_possible','impossible'],support=layouts.tolist(),means=normalized.tolist(),
                gains=mean.tolist(),lower=lo.tolist(),upper=hi.tolist())
    (root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();audit(a.root)
