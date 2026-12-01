"""Evaluate fixed within-run weight averaging against the two actual endpoints."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from dense_motion.neighbor_context import Reader,MOTIONS
from dense_motion.neighbor_context_score import score_layouts
from dense_motion.local_data_scaling import PANELS,paths


@torch.inference_mode()
def evaluate(root,panel):
    baseline=root.parent/'local-data-scaling'
    heads=[]
    for s in (0,1):
        checkpoints=[torch.load(baseline/'results'/f'{s}-576-{step}.pt',map_location='cpu',weights_only=True) for step in (8000,24000)]
        a,b=checkpoints
        assert a.keys()==b.keys()
        avg={}
        for k in a:
            if k in ('scale','center'):
                assert torch.equal(a[k],b[k]);avg[k]=a[k]
            else:avg[k]=(a[k]+b[k])/2
        nets=[]
        for state in (*checkpoints,avg):
            net=Reader(len(state['center']),False);net.load_state_dict(state);nets.append(net.eval())
        heads.append(nets)
    def predict(s,x,adj):
        first,last,avg=[net(x[None],adj)[0] for net in heads[s]]
        return first,last,avg,(first+last)/2
    n=64 if panel==546 else 96
    def folder(motion):
        if panel==546:return root.parent/f'stopping-{panel}-{motion}'
        return paths(root.parent,panel,motion)
    values,verified=score_layouts(panel,n,4,folder,predict)
    if panel!=546:
        with np.load(baseline/f'{panel}-layouts.npz') as old:
            np.testing.assert_array_equal(values[...,:2],old['complete'][...,3:5])
    np.savez_compressed(root/f'{panel}-layouts.npz',values=values)
    result=dict(axes=['movement','seed','paint','reader'],order=['8000','24000','weight_average','logit_average'],
                movements=MOTIONS,verified=verified.tolist(),complete=values.sum(0).tolist(),either_endpoint=values[...,:2].any(-1).sum(0).tolist())
    (root/f'{panel}.json').write_text(json.dumps(result,indent=2)+'\n')
    return values.astype(int)


def decision(root,panels,results):
    threshold=3 if len(panels)>1 else 6
    n=len(results[0])
    rng=np.random.default_rng(546)
    bootstrap=rng.integers(n,size=(len(panels),10000,n))
    gain=[];gate=True
    for j in (0,1):
        diff=np.stack([v[...,2]-v[...,j] for v in results])
        avg=diff.sum(1).mean(0)
        sampled=np.stack([v[ix,1,:,1].sum(1) for v,ix in zip(diff,bootstrap)]).mean(0)
        bounds=np.quantile(sampled,[.025,.975],axis=0).T
        gate &= np.all(avg[1,:,1]>=threshold) and np.all(bounds[:,0]>0) and np.all(avg[0,:,1]>=-3) and np.all(avg[1,:,0]>=-3)
        gain.append(dict(mean_gains=avg.tolist(),prominent_sideways_interval=bounds.tolist()))
    for p in panels:
        d=json.loads((root/f'{p}.json').read_text())
        gate &= min(d['verified']) >= (61 if p==546 else 90)
    if panels==[546]:gate &= np.all(results[0][...,2].sum(0)>=48)
    result=dict(qualifies=bool(gate),panels=panels,over_endpoints=gain)
    name='training' if len(panels)>1 else str(panels[0])+'-gate'
    (root/f'{name}.json').write_text(json.dumps(result,indent=2)+'\n')
    return bool(gate)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--fresh',action='store_true');a=p.parse_args()
    if a.fresh:
        assert json.loads((a.root/'512-gate.json').read_text())['qualifies']
        decision(a.root,[546],[evaluate(a.root,546)])
    else:
        with ProcessPoolExecutor(6) as pool:
            futures=[pool.submit(evaluate,a.root,n) for n in PANELS];banks=[f.result() for f in futures]
        if decision(a.root,list(PANELS),banks):decision(a.root,[512],[evaluate(a.root,512)])
