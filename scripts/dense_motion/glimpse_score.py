"""Score frozen memory checkpoints on unseen, exactly balanced four-glimpse histories."""
from itertools import permutations
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from dense_motion.glimpse_fit import Predictor, ARMS, read_inputs
from dense_motion.three_covers import ASSIGN, histories, remember
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe


def metrics(pred, truth, rd):
    # Dimensions are layout, coordinate permutation, paired history, lower/higher stock.
    hit = abs(pred - truth) < .5
    d = pred[..., 1] - pred[..., 0]
    return {name: describe(vals.reshape(len(pred),-1).mean(1), rd) for name,vals in (
        ('direct',hit),('four',hit[...,0]),('five',hit[...,1]),
        ('joint',hit.all(-1)),('contrast',abs(d-1)<.5),('mean_difference',d),
        ('mean_four',pred[...,0]),('mean_five',pred[...,1]))}


@torch.inference_mode()
def score(root):
    seq = histories()
    rd = draws(4,16,387405)
    stocks = np.array([t for _,_,t,_ in seq]).reshape(1,1,36,2)
    assert np.all(stocks == [4,5])
    idx = np.array([[2*j+n-1 for j,n in zip(site,c,strict=True)] for c,site,_,_ in seq])
    routes = list(permutations(range(4)))
    data = {}
    gates = {}
    raw = {}
    for s in range(2):
        inp,teacher,ids = read_inputs(root/'held',s)
        assert len(set(ids))==64 and np.all((ids>=387000000)&(ids<388000000))
        xx = inp[:,idx]
        y = teacher[:,[ASSIGN.index(stock) for _,_,_,stock in seq]]
        raw[f'future{s}']=y
        data[f'future{s}'] = metrics(y.reshape(64,1,36,2),stocks,rd)
        ref=np.array([[remember(x[:,0],x[:,1:]*32)[0] for x in row] for row in xx]).reshape(64,1,36,2)
        data[f'lookup{s}'] = metrics(ref,stocks,rd)
        for arm in ARMS:
            for step in (1000,3000):
                name=f'{s}-{arm}-{step}'
                model = Predictor(arm)
                model.load_state_dict(torch.load(root/'results'/f'{name}.pt',weights_only=True,map_location='cpu'))
                model.eval()
                preds=[]
                for perm in routes:
                    mixed=xx.copy()
                    mixed[...,1:] = xx[:,:,perm,1:]
                    t=torch.from_numpy(mixed.reshape(-1,4,3).astype(np.float32))
                    preds.append(torch.cat([model(z) for z in t.split(512)]).numpy().reshape(64,36,2))
                    if step==1000:
                        break
                p=np.stack(preds,axis=1)
                raw[name]=p
                full=metrics(p[:,:1],stocks,rd)
                if step==3000:
                    shuffled=metrics(p,stocks,rd)
                    ok=abs(p-stocks)<.5
                    paired=ok.all(-1).mean(-1)
                    loss=describe(paired[:,0]-paired.mean(1),rd)
                    gates[name]=bool(full['direct'][0]>=.85 and full['joint'][0]>=.75 and full['contrast'][0]>=.75 and loss[0]>=.15)
                    data[name+'-permuted']=shuffled
                    full['shuffle_joint_drop']=loss
                data[name]=full
    np.savez_compressed(root/'held-outputs.npz',**raw)
    (root/'summary.json').write_text(json.dumps(dict(systems=data,gates=gates),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    score(p.parse_args().root)
