"""Can soft teaching from a matched stronger clip improve weak single-clip grouping?"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.constant_area_fit import PairReader, train
from dense_motion.native_forecast_groups import banks, rows_for

ARMS = [(name,'x',label) for name,label in [('matched','matched'),('filmed','y'),
                                             ('weak_self','weak_self'),('wrong_movie','wrong_movie')]]
LOCK = 'native-motion-student-lock.json'


def model(path):
    net=PairReader()
    net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    return net.eval()


@torch.inference_mode()
def targets(weak, strong, seed, net):
    parts=[]
    for q,t,end in np.ndindex(2,2,2):
        keys=[key for key in weak if key[:4]==(seed,q,t,end)]
        worlds=sorted(k[-1] for k in keys)
        for key in keys:
            row=weak[key]
            valid=np.isfinite(row['y'])
            if not valid.any():
                continue
            x=row['single_forecast'][0][valid]
            y=(1-row['y'][valid]).astype(np.float32)
            if end:
                parts.append((x,y,y,y,y))
                continue
            w=key[-1]
            other_key=(seed,q,t,0,worlds[(worlds.index(w)+1)%len(worlds)])
            teacher=[]
            for source in (strong[key],row,strong[other_key]):
                np.testing.assert_array_equal(row['pair'],source['pair'])
                inp=source['single_forecast'][0][valid]
                prob=net(torch.from_numpy(inp)).sigmoid().numpy()
                teacher.append(.5*(prob+y))
            parts.append((x,y,*teacher))
    return parts


def prepare(root):
    from dense_motion.native_strong_separation import paired_rows
    home=root.parent
    upload=root/'upload'
    upload.mkdir(exist_ok=True)
    base=home/'native-forecast-groups'
    nets=[model(base/'results'/f'{s}-forecast.pt') for s in (0,1)]
    chunks=[[],[]]
    counts=[[],[]]
    coverage={}
    for panel in (509,511):
        verified=0
        for f in sorted(banks(root,panel).glob('*.pkl.gz')):
            rows=paired_rows(home,panel,int(f.name.split('.')[0]))
            if rows is None:continue
            verified+=1
            for s,net in enumerate(nets):
                parts=targets(*rows,s,net)
                if parts:
                    block=list(map(np.concatenate,zip(*parts)))
                    chunks[s].append(block)
                    counts[s].append(len(block[1]))
        coverage[panel]=verified
    lock={}
    for s in (0,1):
        x,y,matched,self_target,wrong=map(np.concatenate,zip(*chunks[s]))
        with np.load(base/'upload'/f'{s}-training.npz') as original:
            for actual,key in ((x,'x'),(y,'y'),(counts[s],'count')):
                np.testing.assert_array_equal(actual,original[key])
            assert all(np.isfinite(a).all() and (a>=0).all() and (a<=1).all() for a in (matched,self_target,wrong))
            assert not np.array_equal(matched,wrong)
            path=upload/f'{s}-training.npz'
            np.savez_compressed(path,x=x,y=y,matched=matched,weak_self=self_target,wrong_movie=wrong,
                                table=original['table'],count=original['count'])
        lock[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    qualified=min(coverage.values())>=90
    (root/'quality.json').write_text(json.dumps(dict(qualifies=qualified,coverage=coverage),indent=2)+'\n')
    if qualified:Path(__file__).with_name(LOCK).write_text(json.dumps(lock,indent=2)+'\n')


@torch.inference_mode()
def evaluate(root,panel):
    from dense_motion.group_consistency import correct
    n=64 if panel==562 else 96
    nets=[[model(root/'results'/f'{s}-{name}.pt') for name,_,_ in ARMS] for s in (0,1)]
    flags=np.zeros((n,2,2,len(ARMS)),bool)
    verified=0
    for i in range(n):
        c,k=divmod(i,n//4)
        ident=panel*1000000+c*200000+k*1000
        f=banks(root,panel)/f'{ident}.pkl.gz'
        if not f.is_file():
            assert f.with_name(f'{ident}.rejected').is_file()
            continue
        rows=rows_for(f)
        if rows is None:continue
        verified+=1
        flags[i]=True
        for (s,q,t,end,w),row in rows.items():
            x=torch.from_numpy(row['single_forecast'][0])
            for a,net in enumerate(nets[s]):
                flags[i,s,q,a] &= correct(row,net(x).numpy()>0)
    counts=flags.sum(0)
    if n==96:
        with np.load(root.parent/'native-forecast-groups'/f'{panel}-layouts.npz') as ref:
            np.testing.assert_allclose(counts[...,1],ref['complete'][...,0].sum(0),atol=1,rtol=0)
    diff=flags[:,:,1,0,None].astype(int)-flags[:,:,1,1:]
    idx=np.random.default_rng(panel).integers(n,size=(10000,n))
    low,high=np.quantile(diff[idx].sum(1),[.025,.975],axis=0)
    out=dict(verified=verified,complete=counts.tolist(),arms=[a for a,_,_ in ARMS],
             gains=diff.sum(0).tolist(),lower=low.tolist(),upper=high.tolist())
    if n==64:
        out['qualifies']=bool(verified>=61 and (counts[...,0]>=48).all() and (diff.sum(0)>=6).all() and (low>0).all())
    (root/f'{panel}.json').write_text(json.dumps(out,indent=2)+'\n')
    np.savez_compressed(root/f'{panel}-layouts.npz',complete=flags)
    return out


def assess(root):
    panels=[evaluate(root,n) for n in (509,511)]
    gains=np.array([p['gains'] for p in panels])
    scores=np.array([p['complete'] for p in panels])
    passed=bool(min(p['verified'] for p in panels)>=90 and (scores[:,:,1,0]>=48).all()
                and (gains>=0).all() and (gains.mean(0)>=6).all())
    (root/'training.json').write_text(json.dumps(dict(qualifies=passed),indent=2)+'\n')
    if passed:
        from dense_motion.native_strong_separation import gather
        with ProcessPoolExecutor(8) as pool:
            jobs=[pool.submit(gather,root.parent,562,c,f,False) for c,f in np.ndindex(4,2)]
            for task in jobs:task.result()
        evaluate(root,562)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('prepare','train','assess'))
    p.add_argument('root',type=Path)
    p.add_argument('out',nargs='?',type=Path)
    a=p.parse_args()
    if a.mode=='prepare':prepare(a.root)
    elif a.mode=='train':train(a.root,a.out,arms=ARMS,lock=LOCK,steps=8000,training_file='{seed}-training.npz')
    else:assess(a.root)
