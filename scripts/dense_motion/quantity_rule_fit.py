"""Fit a two-step controller from worked triples and observed held query endings."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


class Controller(nn.Module):
    def __init__(self):
        super().__init__()
        self.view = nn.Sequential(nn.Linear(3,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.context = nn.Sequential(nn.Linear(64,64),nn.SiLU())
        self.actions = nn.ModuleList([nn.Linear(64,n) for n in (3,3,2)])

    def forward(self, examples):
        summary = self.context(self.view(examples/5).mean(1))
        return [action(summary) for action in self.actions]


def choices(logits):
    first,second,reuse = (v.argmax(1) for v in logits)
    return (first*3+second)*2+reuse


def fit(folder, out, exposure=False):
    path = folder/('exposure.npz' if exposure else 'episodes.npz')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != Path(__file__).with_name('rule-exposure.sha256' if exposure else 'rule-small.sha256').read_text().strip():
        raise ValueError('Unexpected episode bank')
    out.mkdir(exist_ok=True,parents=True)
    stats = []
    with np.load(path) as z:
        for seed in (0,1):
            arms = ('neither','left','right','both') if exposure else ('worked','shuffled')
            for arm_index,name in enumerate(arms):
                prefix = name + '_' if exposure else ''
                examples = torch.tensor(z[f'{prefix}worked{seed}'],device='cuda')
                pred = torch.tensor(z[f'{prefix}choices{seed}'],device='cuda')
                target = torch.tensor(z[f'{prefix}ending{seed}'],device='cuda')
                reward = (-(pred-target[:,None]).square()/(2*.25**2)).nan_to_num(nan=-1e5)
                obs = examples
                if name == 'shuffled':
                    rng = np.random.default_rng(890+seed)
                    perm = np.arange(len(obs))
                    for q in np.unique(z['query'],axis=0):
                        ix = np.flatnonzero((z['query']==q).all(1))
                        perm[ix] = rng.permutation(ix)
                    obs = examples[perm]
                torch.manual_seed(seed)
                model = Controller().cuda()
                opt = torch.optim.Adam(model.parameters(),lr=.001)
                rng = torch.Generator(device='cuda').manual_seed(1890+seed)
                for step in range(1,3001):
                    ix = torch.randint(len(obs),(128,),device='cuda',generator=rng)
                    a,b,c = [v.log_softmax(1) for v in model(obs[ix])]
                    weight = a[:,:,None,None]+b[:,None,:,None]+c[:,None,None,:]
                    loss = -(weight.flatten(1)+reward[ix]).logsumexp(1).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    if step%500==0:
                        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                        print('operator_step',(len(arms)*seed+arm_index)*3000+step,flush=True)
                with torch.no_grad():
                    selected=choices(model(obs))
                    result=pred.gather(1,selected[:,None]).flatten()
                    good=(abs(result-target)<.5).float()
                    stats.append(dict(seed=seed,arm=name,source_accuracy=good.mean().item(),
                                      program_counts=selected.bincount(minlength=18).cpu().tolist()))
                torch.save(model.cpu().state_dict(),out/f'{seed}-{name}.pt')
    (out/'fit.json').write_text(json.dumps(dict(sha256=digest,rows=stats),indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--exposure',action='store_true')
    args=p.parse_args()
    fit(args.path,args.out,args.exposure)
