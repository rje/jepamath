"""Held-out changes to previously observed stocks with matched ordered scalar inputs."""
from collections import Counter
from itertools import combinations, product
from pathlib import Path
import argparse
import json

import numpy as np
import torch

from dense_motion.glimpse_fit import Predictor, ARMS, read_inputs
from dense_motion.glimpse_score import metrics
from dense_motion.three_covers import ASSIGN, SCHEDULES, remember
from learned_contributions.evaluate import draws


def schedule():
    result = []
    for counts in SCHEDULES:
        first = [(i,j) for i,j in combinations(range(4),2) if (counts[i],counts[j])==(2,1)]
        second = [(i,j) for i,j in combinations(range(4),2) if (counts[i],counts[j])==(1,2)]
        for old,new,site,order in product(first,second,range(3),range(2)):
            other = [p for p in range(3) if p!=site][::1 if order==0 else -1]
            pair=[]
            for positions, total in [(old,4),(new,5)]:
                route = tuple(site if i in positions else other[n-1] for i,n in enumerate(counts))
                values = dict(zip(route,counts,strict=True))
                assignment = tuple(values[j] for j in range(3))
                assert sum(assignment)==total
                idx = tuple(2*j+n-1 for j,n in zip(route,counts,strict=True))
                pair.append((idx, assignment))
            assert sorted(pair[0][0])==sorted(pair[1][0])
            result.append(pair)
    for feature in [lambda x:tuple(i//2 for i in x),lambda x:tuple(i%2 for i in x),
                    *(lambda x,j=j:x[j] for j in range(4))]:
        assert Counter(feature(p[0][0]) for p in result)==Counter(feature(p[1][0]) for p in result)
    return result


@torch.inference_mode()
def run(root):
    pairs=schedule()
    flat=[item for pair in pairs for item in pair]
    idx=np.array([indexes for indexes,_ in flat])
    expected=np.array([4,5])
    data={}
    rd=draws(4,16,388117)
    for s in (0,1):
        inp,teacher,ids=read_inputs(root/'update',s)
        assert len(set(ids))==64 and np.all((ids>=388000000)&(ids<389000000))
        x=inp[:,idx]
        future=teacher[:,[ASSIGN.index(a) for _,a in flat]]
        models={'future':future}
        for name,views in [('latest',x),('first',x[:,:,::-1])]:
            models[name]=np.array([[remember(v[:,0],v[:,1:]*32)[0] for v in row] for row in views])
        for arm in ARMS:
            net=Predictor(arm)
            net.load_state_dict(torch.load(root/'results'/f'{s}-{arm}-3000.pt',weights_only=True,map_location='cpu'))
            net.eval()
            t=torch.tensor(x.reshape(-1,4,3),dtype=torch.float32)
            models[arm]=torch.cat([net(a) for a in t.split(512)]).numpy()
        for name,pred in models.items():
            data[f'{s}_{name}']=metrics(pred.reshape(64,1,len(pairs),2),expected,rd)
    (root/'update-summary.json').write_text(json.dumps(dict(pairs_per_layout=len(pairs),systems=data),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    run(p.parse_args().root)
