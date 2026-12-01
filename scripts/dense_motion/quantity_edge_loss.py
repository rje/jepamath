"""Locate the exact per-target scalar minimizer of the current four-card loss."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def run(root):
    with np.load(root.parent/'quantity-inferred-code/upload/student.npz') as z:
        bank=z['stock'];labels=z['labels'];matches=z['matches']
    results=[]
    for seed in (0,1):
        b=torch.from_numpy(bank[:,:,seed])
        temp=(b[:,1:]-b[:,:-1]).square().sum(-1).median().item()
        scale=32/temp
        candidates=bank[matches[:,1],:,seed,0].astype(float)
        ix=labels[:,:,:,seed].reshape(len(matches),-1)
        target=np.take_along_axis(candidates,ix,axis=1)
        span=np.ptp(candidates,axis=1)[:,None]
        low=target-span;high=target+span
        def derivative(y):
            logits=-scale*(y[:,:,None]-candidates[:,None])**2
            probs=np.exp(logits-logits.max(-1,keepdims=True));probs/=probs.sum(-1,keepdims=True)
            return y+np.sum(probs*candidates[:,None],axis=-1)-2*target
        for _ in range(45):
            mid=(low+high)/2
            sign=derivative(mid)>0
            high=np.where(sign,mid,high);low=np.where(sign,low,mid)
        result=(low+high)/2
        assert np.max(np.abs(derivative(result)))<1e-9
        diff=result-target
        results.append(dict(displacement=[float(diff[ix==i].mean()) for i in range(4)],
                            count=[int((ix==i).sum()) for i in range(4)],temperature=temp))
    good=all(r['displacement'][0]<=-.10 and r['displacement'][-1]>=.10 for r in results)
    root.mkdir(parents=True,exist_ok=True)
    (root/'loss-check.json').write_text(json.dumps(dict(qualified=good,results=results),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root.resolve())
