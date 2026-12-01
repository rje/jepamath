"""Compare demonstration representations and outcome objectives using the same physical episodes."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

from dense_motion.quantity_sign_fit import network

ARMS=('shared-risk','raw-likelihood','shared-likelihood')


def head(arm):
    return network() if arm.startswith('raw') else nn.Sequential(nn.Linear(2,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1))


def logits(net,arm,x,candidates):
    if arm.startswith('raw'):return net(x/5)
    features=torch.stack((candidates.nan_to_num(),x[:,2,None].expand_as(candidates)),dim=-1)/5
    return net(features).squeeze(-1).masked_fill(~candidates.isfinite(),-1e9)


@torch.inference_mode()
def stage(home):
    from dense_motion.quantity_three_signs import frozen_operations
    old=home/'quantity-sign-selector';root=home/'quantity-sign-compare';dest=root/'upload';dest.mkdir(parents=True,exist_ok=True)
    with np.load(old/'upload/episodes.npz') as z:data=dict(z)
    with np.load(old/'physical.npz') as z:cards=z['cards']
    for s in (0,1):
        # The source audit verified all calibration cards. Use an observed deck.
        assert np.all(cards[:,s]==np.arange(1,11))
        x=data[f'x{s}'];unique,inv=np.unique(x,axis=0,return_inverse=True)
        pred=frozen_operations(home,s)(np.repeat(cards[:1,s],len(unique),axis=0),unique[:,0],unique[:,1])
        data[f'demo_candidates{s}']=pred[inv.reshape(-1)].astype('f')
    path=dest/'comparison.npz';np.savez_compressed(path,**data);digest=hashlib.sha256(path.read_bytes()).hexdigest()
    Path(__file__).with_name('sign-comparison.sha256').write_text(digest+'\n')
    (root/'preflight.json').write_text(json.dumps(dict(qualified=True,sha256=digest,episodes=json.loads((old/'preflight.json').read_text())['sha256']))+'\n')


def fit(source,out):
    path=source/'comparison.npz';digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==Path(__file__).with_name('sign-comparison.sha256').read_text().strip()
    out.mkdir(exist_ok=True,parents=True);logs=[]
    with np.load(path) as z:
        for s in (0,1):
            x=torch.tensor(z[f'x{s}'],device='cuda');demo=torch.tensor(z[f'demo_candidates{s}'],device='cuda')
            c=torch.tensor(z[f'candidates{s}'],device='cuda');y=z[f'y{s}'];query=z[f'query{s}']
            for i,arm in enumerate(ARMS):
                for j,control in enumerate(('observed','shuffled')):
                    labels=y.copy()
                    if j:
                        rng=np.random.default_rng(858+s)
                        for pair in np.unique(query,axis=0):
                            ix=np.where((query==pair).all(1))[0];labels[ix]=y[rng.permutation(ix)]
                    err=(c-torch.tensor(labels,device='cuda')[:,None]).square();dist=(-err/(2*.25**2)).softmax(-1)
                    torch.manual_seed(s);net=head(arm).cuda();opt=torch.optim.Adam(net.parameters(),lr=.001)
                    rng=torch.Generator(device='cuda').manual_seed(1858+s)
                    for t in range(1,3001):
                        ix=torch.randint(len(x),(128,),device='cuda',generator=rng)
                        outlog=logits(net,arm,x[ix],demo[ix])
                        loss=(outlog.softmax(-1)*err[ix]).sum(-1).mean() if arm.endswith('risk') else -(outlog.log_softmax(-1)*dist[ix]).sum(-1).mean()
                        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                        if t%500==0:
                            assert torch.isfinite(loss)
                            print('operator_step',((s*3+i)*2+j)*3000+t,flush=True)
                    with torch.inference_mode():
                        pick=logits(net,arm,x,demo).argmax(-1)
                        pred=c.gather(1,pick[:,None]).flatten().cpu().numpy()
                    logs.append(dict(seed=s,arm=arm,control=control,source_within_half=float(np.mean(abs(pred-y)<.5)),
                                choices=np.bincount(pick.cpu(),minlength=3).tolist()))
                    torch.save(net.cpu().state_dict(),out/f'{s}-{arm}-{control}.pt')
    (out/'fit.json').write_text(json.dumps(dict(sha256=digest,rows=logs),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    if a.out:fit(a.path,a.out)
    else:stage(a.path.resolve())
