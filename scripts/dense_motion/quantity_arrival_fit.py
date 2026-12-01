"""Learn a recurrent stop policy from visual arrival pulses and a grounded request."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(2,32,batch_first=True)
        self.readout=nn.Linear(32,1)

    def forward(self,x):
        sequence,_=self.gru(x)
        return self.readout(sequence).squeeze(-1)


def stage(home):
    if not json.loads((home/'quantity-arrival-848/pilot.json').read_text())['qualified']:return
    source=home/'quantity-product-stops'
    with np.load(source/'observations.npz') as z:series=z['series']
    dest=home/'quantity-arrival-memory';upload=dest/'upload';upload.mkdir(exist_ok=True,parents=True)
    data={};counts=[]
    with np.load(source/'upload/stops.npz') as z:
        for s in (0,1):
            requests=[];stocks=[]
            for i in np.unique(z[f'movie{s}']):
                codes=z[f'x{s}'][z[f'movie{s}']==i,0]
                assert len(set(codes))==1
                requests.append(codes[0]);stocks.append(series[i//series.shape[2],s,i%series.shape[2]])
            stocks=np.array(stocks)
            pulses=np.diff(stocks,axis=1,prepend=0)>0
            assert pulses.any(1).all()
            last=stocks.shape[1]-1-pulses[:,::-1].argmax(1)
            y=np.arange(stocks.shape[1])>=last[:,None]
            req=np.broadcast_to(np.array(requests)[:,None],stocks.shape)
            data[f'x{s}']=np.stack((req/5,pulses),axis=-1).astype('f')
            data[f'y{s}']=y.astype('f');counts.append([int(y.size-y.sum()),int(y.sum())])
    p=upload/'streams.npz';np.savez_compressed(p,**data);digest=hashlib.sha256(p.read_bytes()).hexdigest()
    Path(__file__).with_name('arrival-streams.sha256').write_text(digest+'\n')
    (dest/'preflight.json').write_text(json.dumps(dict(qualified=True,movies=[len(data[f'x{s}']) for s in (0,1)],labels=counts,sha256=digest))+'\n')


def fit(source,out):
    file=source/'streams.npz';digest=hashlib.sha256(file.read_bytes()).hexdigest()
    assert digest==Path(__file__).with_name('arrival-streams.sha256').read_text().strip()
    out.mkdir(exist_ok=True,parents=True);logs=[]
    with np.load(file) as z:
        for s in (0,1):
            xs=z[f'x{s}'];truth=z[f'y{s}'];x=torch.tensor(xs,device='cuda')
            for ai,arm in enumerate(('observed','shuffled')):
                labels=truth.copy();rng=np.random.default_rng(848+s)
                if ai:
                    for value in np.unique(xs[:,0,0]):
                        idx=np.flatnonzero(xs[:,0,0]==value);labels[idx]=truth[rng.permutation(idx)]
                y=torch.tensor(labels,device='cuda')
                torch.manual_seed(s);net=Reader().cuda();opt=torch.optim.Adam(net.parameters(),lr=.001)
                draws=torch.Generator(device='cuda').manual_seed(1848+s)
                pos_weight=torch.tensor((labels.size-labels.sum())/labels.sum(),device='cuda',dtype=torch.float32)
                for t in range(1,4001):
                    ix=torch.randint(len(x),(64,),device='cuda',generator=draws)
                    loss=nn.functional.binary_cross_entropy_with_logits(net(x[ix]),y[ix],pos_weight=pos_weight)
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                    if t%500==0:
                        assert torch.isfinite(loss)
                        print('operator_step',(2*s+ai)*4000+t,flush=True)
                with torch.inference_mode():
                    pred=net(x).ge(0).cpu().numpy()
                logs.append(dict(seed=s,arm=arm,frame_accuracy=float((pred==truth).mean()),
                                 full_movie_accuracy=float((pred==truth).all(1).mean())))
                torch.save(net.cpu().state_dict(),out/f'{s}-{arm}.pt')
    (out/'fit.json').write_text(json.dumps(dict(sha256=digest,rows=logs),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    if a.out:fit(a.path,a.out)
    else:stage(a.path.resolve())
