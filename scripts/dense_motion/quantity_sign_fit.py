"""Learn to select among frozen physical operations from a worked example."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn


def network():
    return nn.Sequential(nn.Linear(3,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,3))


def fit(source,out):
    path=source/'episodes.npz';digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==Path(__file__).with_name('sign-episodes.sha256').read_text().strip()
    out.mkdir(exist_ok=True,parents=True);logs=[]
    with np.load(path) as z:
        for s in (0,1):
            x=torch.tensor(z[f'x{s}'],device='cuda')/5
            c=torch.tensor(z[f'candidates{s}'],device='cuda')
            truth=z[f'y{s}'];q=z[f'query{s}']
            for ai,arm in enumerate(('observed','shuffled')):
                labels=truth.copy()
                if ai:
                    rng=np.random.default_rng(858+s)
                    for pair in np.unique(q,axis=0):
                        ix=np.where((q==pair).all(1))[0];labels[ix]=truth[rng.permutation(ix)]
                err=(c-torch.tensor(labels,device='cuda')[:,None]).square()
                torch.manual_seed(s);net=network().cuda();opt=torch.optim.Adam(net.parameters(),lr=.001)
                draws=torch.Generator(device='cuda').manual_seed(1858+s)
                for t in range(1,3001):
                    ix=torch.randint(len(x),(128,),generator=draws,device='cuda')
                    loss=(net(x[ix]).softmax(-1)*err[ix]).sum(-1).mean()
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                    if t%500==0:
                        assert torch.isfinite(loss)
                        print('operator_step',(s*2+ai)*3000+t,flush=True)
                with torch.inference_mode():
                    chosen=net(x).argmax(-1)
                    pred=c.gather(1,chosen[:,None]).flatten().cpu().numpy()
                logs.append(dict(seed=s,arm=arm,source_within_half=float(np.mean(abs(pred-truth)<.5)),choice_histogram=np.bincount(chosen.cpu(),minlength=3).tolist()))
                torch.save(net.cpu().state_dict(),out/f'{s}-{arm}.pt')
    (out/'fit.json').write_text(json.dumps(dict(sha256=digest,rows=logs),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();fit(a.source,a.out)
