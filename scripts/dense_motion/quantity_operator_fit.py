"""Learn an update from a filmed event and an independent visual stock."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def read_stocks(folder):
    targets, layouts, starts = [], [], []
    for p in sorted((folder / 'vectors').glob('*.npz')):
        with np.load(p) as z:
            for k in np.flatnonzero(z['valid']):
                targets.append(z['emb'][k])
                layouts.append(int(p.stem))
                starts.append(2 + k // 2)
    return np.array(targets, dtype='f'), np.array(layouts), np.array(starts)


def read_events(folder):
    records, ids = [], []
    for p in sorted((folder / 'events').glob('*.npz')):
        with np.load(p) as z:
            v = z['states'][:, :, :, 2]
            records.append(np.stack((v[0], np.repeat(v[0,:1], 2, axis=0), v[1])))
            ids.append(int(p.stem))
    return np.asarray(records, dtype='f'), np.asarray(ids)


def prepare(root):
    home = root.parent
    train = home/'quantity-operator-train'
    dev = home/'quantity-operator-dev'
    required = {'train': (train, 96, 144), 'development': (dev, 32, 48)}
    seen = set()
    coverage = {}
    for label, (folder, layout_count, minimum) in required.items():
        counts = json.loads((folder/'admission.json').read_text())['stocks']
        assert min(counts) >= minimum
        paths = sorted((folder/'films').glob('*.npz'))
        assert len(paths) == len(list((folder/'vectors').glob('*.npz'))) == layout_count
        for p in paths:
            with np.load(p) as z:
                for stock in z['frames']:
                    digest = hashlib.sha256(stock[-1].tobytes()).digest()
                    if digest in seen:raise ValueError('Repeated full-stock movie')
                    seen.add(digest)
        coverage[label] = counts
    x, layouts, starts = read_stocks(train)
    e, ids = read_events(root)
    assert len(e) == len(set(ids)) == 512 and np.all(ids//1000000 == 321)
    assert json.loads((dev/'retrieval.json').read_text())['qualified']
    use = starts < 4
    upload = root/'upload'
    upload.mkdir(exist_ok=True)
    p = upload/'operator.npz'
    np.savez_compressed(p, targets=x[use], events=e, layouts=layouts[use], event_ids=ids)
    lock = hashlib.sha256(p.read_bytes()).hexdigest()
    Path(__file__).with_name('quantity-operator-lock.json').write_text(json.dumps({'operator.npz':lock})+'\n')
    record = dict(qualified=True, stocks=coverage, fitting_stocks=int(use.sum()), distinct_movies=len(seen), events=len(ids))
    (root/'preflight.json').write_text(json.dumps(record,indent=2)+'\n')


class Update(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=self.network()
        self.register_buffer('center', torch.zeros(3,32))
        self.register_buffer('spread', torch.ones(3,32))
        self.register_buffer('offset', torch.zeros(32))
        self.register_buffer('scale',torch.ones(()))

    @staticmethod
    def network():
        return nn.Sequential(nn.Linear(96,256),nn.GELU(),nn.Linear(256,128),nn.GELU(),nn.Linear(128,32))

    @torch.no_grad()
    def calibrate(self, e, targets, queries=None):
        queries=targets[:,1] if queries is None else queries
        for i,v in enumerate((e[:,:,0].flatten(0,1),e[:,:,1].flatten(0,1),queries)):
            self.center[i].copy_(v.mean(0))
            self.spread[i].copy_(v.std(0,unbiased=False).clamp_min(1e-8))
        self.offset.copy_(targets.mean((0,1)))
        self.scale.copy_((targets-self.offset).square().mean().sqrt().clamp_min(1e-8))

    def forward(self,before,after,query):
        inputs=torch.stack((before,after,query),-2)
        return self.net(((inputs-self.center)/self.spread).flatten(-2))*self.scale+self.offset


class AffineUpdate(Update):
    @staticmethod
    def network():
        return nn.Sequential(nn.Linear(64,128),nn.GELU(),nn.Linear(128,64),nn.GELU(),nn.Linear(64,32*33))

    def forward(self,before,after,query):
        events=(torch.stack((before,after),-2)-self.center[:2])/self.spread[:2]
        coefficients=self.net(events.flatten(-2)).unflatten(-1,(32,33))
        matrix=coefficients[...,:32]/(32**.5)
        stock=(query-self.center[2])/self.spread[2]
        result=(matrix@stock.unsqueeze(-1)).squeeze(-1)+coefficients[...,32]
        return result*self.scale+self.offset


def fit(folder, out, affine=False, curriculum=False):
    path=folder/'operator.npz'
    lockfile='quantity-curriculum-lock.json' if curriculum else 'quantity-operator-lock.json'
    lock=json.loads(Path(__file__).with_name(lockfile).read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==lock[path.name]
    with np.load(path) as z:
        events=torch.from_numpy(z['events']).cuda()
        stocks=torch.from_numpy(z['targets']).cuda()
    out.mkdir(parents=True,exist_ok=True)
    for seed in range(2):
        e=events[:,:,:,seed];y=stocks[:,:,seed]
        temp=(y[:,[0,0,1]]-y[:,[1,2,2]]).square().sum(-1).median().clamp_min(1e-10)
        rng=np.random.default_rng(70010+seed)
        draws=[torch.tensor(rng.integers(n,size=(10000,64)),device='cuda') for n in (len(y),len(e),3,3)]
        batch=torch.arange(64,device='cuda')
        for arm_index,arm in enumerate(('proper','shuffled')):
            path=out/f'{seed}-{arm}.pt'
            if path.exists():continue
            torch.manual_seed(70021+seed)
            net=(AffineUpdate() if affine else Update()).cuda();net.calibrate(e,y)
            opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01)
            for step,(st,ev,action,shift) in enumerate(zip(*draws,strict=True),1):
                correct=action if arm=='proper' else (action+shift)%3
                candidates=y[st];movie=e[ev,action]
                prediction=net(movie[:,0],movie[:,1],candidates[:,1])
                squared=(prediction[:,None]-candidates).square().sum(-1)/temp
                loss=F.cross_entropy(-squared,correct)+squared[batch,correct].mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%500==0:
                    assert torch.isfinite(loss)
                    print('operator_step',(seed*2+arm_index)*10000+step,float(loss.detach()),flush=True)
            tmp=path.with_suffix('.tmp');torch.save(net.cpu().state_dict(),tmp);tmp.replace(path)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--affine',action='store_true');p.add_argument('--curriculum',action='store_true');a=p.parse_args()
    if a.out:fit(a.folder,a.out,a.affine,a.curriculum)
    else:prepare(a.folder.resolve())
