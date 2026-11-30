"""Compare an explicitly symmetric geometry-sensitive reader with its matched RGB-only control."""
from pathlib import Path
from itertools import product
import argparse
import json
import numpy as np
import torch

from dense_motion.endpoint_motion_fit import ARMS,Reader,inputs,control
from dense_motion.direction_practice_score import read,physical_queries,draws,describe,stock_test,tensors,reader


@torch.inference_mode()
def votes(root,b,s,baseline):
    # Both historical readers use their own frozen motion bottleneck and full original appearance inputs.
    x,base=tensors(b)
    for label,path in [('parent',root.parent/'temporal-connection/results'/f'{s}-temporal-8000.pt'),
                       ('balanced',root.parent/'direction-balanced-practice/results'/f'{s}-balanced-8000.pt')]:
        net=reader().eval();net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        yield label,(base+net(x).flatten()).numpy()<0
    if 'y' in b:yield 'removal',b['y']==0
    if baseline:return
    data=inputs(b['features'],b['available'],b['geometry'])
    for arm in ARMS:
        inp=control(data,arm)
        for step in (2000,8000):
            net=Reader().eval();net.load_state_dict(torch.load(root/'results'/f'{s}-{arm}-{step}.pt',weights_only=True,map_location='cpu'))
            yield f'{arm}-{step}',torch.cat([net(v) for v in inp.split(2048)]).numpy()<0


def branch(root,baseline):
    stats,delta,archive,gates={},{},{},{}
    rd=draws(4,16,479817)
    for s in (0,1):
        b=read(root.parent/'endpoint-motion-held/bank',s);ids=b['ids']
        assert len(set(ids))==len(ids)==64 and (ids//1000000==479).all()
        np.testing.assert_array_equal(archive.setdefault('ids',ids),ids)
        for arm,j in votes(root,b,s,baseline):
            h,_=physical_queries(b,j,settings=6)
            for d in (0,1):
                full=[]
                for q,g in product((0,1),range(3)):
                    hits=h[:,q,g+3*d];v=hits.all((1,2));k=f'{s}_{d}_{q}_{g}_{arm}'
                    full.append(v);archive[k]=v
                    stats[k]=dict(complete=describe(v,rd),direct=describe(hits.mean((1,2)),rd))
                k=f'{s}_{d}_{arm}';mean=archive[k]=np.mean(full,axis=0);stats[k]=describe(mean,rd)
                if arm=='trajectory-8000':
                    for ref in ('appearance-8000','balanced'):delta[k+'_vs_'+ref]=describe(mean-archive[f'{s}_{d}_{ref}'],rd)
                    e=delta[k+'_vs_appearance-8000']
                    gates[f'{s}_{d}']=bool(mean.mean()>=.75 and e[0]>=.10 and e[1]>0 and delta[k+'_vs_balanced'][0]>=-.05)
    tag='baseline' if baseline else 'final'
    np.savez_compressed(root/f'branch-{tag}-layouts.npz',**archive)
    (root/f'branch-{tag}.json').write_text(json.dumps(dict(systems=stats,effects=delta,gates=gates),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('test',choices=('branch','forward','reverse'));p.add_argument('--panel',type=int,choices=(470,480),default=470);p.add_argument('--baseline',action='store_true')
    a=p.parse_args()
    if a.test=='branch':branch(a.root,a.baseline)
    else:stock_test(a.root,a.baseline,'baseline' if a.baseline else 'final',a.panel,a.test,source=a.root/f'stock-{a.panel}',reader_fn=votes)
