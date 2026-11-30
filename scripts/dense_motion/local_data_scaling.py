"""Distinguish additional training scenes from additional updates for the same local head."""
import argparse
import hashlib
import json
import shutil
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dense_motion.extra_removal_fit import draw
from dense_motion.neighbor_context import Reader,prepare as prepare_pair
from dense_motion.passive_contact_fit import save,verify

LOCK='local-data-scaling-lock.json'
PANELS=(509,511,528,529,530,531)


def paths(home,panel,motion):
    prefix='selected-lesson' if panel==509 else 'stopping' if panel in (511,512,532) else 'data-scaling'
    return home/f'{prefix}-{panel}-{motion}'


def prepare(root):
    from dense_motion.localized_probes import read
    home=root.parent;upload=root/'upload';upload.mkdir(exist_ok=True)
    signatures={}
    for panel in (*PANELS,512):
        by_paint=[set(),set()];folder=paths(home,panel,'lateral')
        files=list(folder.glob('*.pkl.gz'))
        assert len(files)+len(list(folder.glob('*.rejected')))==96
        for f in files:
            d=read(f)
            for q in (0,1):by_paint[q].add(d['starts'][q])
        assert all(len(v)==len(files) for v in by_paint)
        signatures[panel]=by_paint
    overlaps={f'{a}_{b}':[len(x&y) for x,y in zip(signatures[a],signatures[b])] for a,b in combinations(signatures,2)}
    disjoint=not any(any(v) for v in overlaps.values())
    checks={'first_frame_overlap':overlaps,'disjoint':disjoint,'banks':{}}
    baseline=home/'neighboring-motion'
    verify(baseline/'upload','neighbor-context-lock.json')
    checks['banks'].update(json.loads((baseline/'quality.json').read_text()))
    for s in (0,1):shutil.copyfile(baseline/'upload'/f'{s}.npz',upload/f'0-{s}.npz')
    for j in (1,2):
        quality=root/f'bank-{j}-quality.json';destination=root/f'bank-{j}'
        passed=prepare_pair(root,PANELS[2*j:2*j+2],upload=destination,quality_path=quality,lock_name=None)
        checks['banks'].update(json.loads(quality.read_text()))
        if passed:
            for s in (0,1):shutil.copyfile(destination/f'{s}.npz',upload/f'{j}-{s}.npz')
    checks['qualifies']=disjoint and all(all(a['seed_gates']) for a in checks['banks'].values())
    if checks['qualifies']:
        lock={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in upload.glob('*.npz')}
        assert len(lock)==6
        Path(__file__).with_name(LOCK).write_text(json.dumps(lock,indent=2)+'\n')
    (root/'quality.json').write_text(json.dumps(checks,indent=2)+'\n')


def train(root,out):
    verify(root,LOCK);out.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        packs=[]
        for j in range(3):
            with np.load(root/f'{j}-{s}.npz') as p:
                x,adj,y,center,scale=[torch.from_numpy(p[k]).cuda() for k in ('x','adj','y','center','scale')]
                tables=[(p[f'table{i}'],p[f'count{i}']) for i in range(4)]
            if packs:
                torch.testing.assert_close(center,packs[0][3]);torch.testing.assert_close(scale,packs[0][4])
            packs.append((x,adj.float(),y,center,scale,tables))
        max_edges=max(pack[0].shape[1] for pack in packs)
        for a,layouts in enumerate((192,576)):
            last=out/f'{s}-{layouts}-24000.pt'
            continuation=out/f'{s}-{layouts}-24000-training.pt'
            if last.exists() and continuation.exists():
                assert (out/f'{s}-{layouts}-8000.pt').exists()
                continue
            torch.manual_seed(526100+s);rng=np.random.default_rng(526200+s)
            net=Reader(len(center),False).cuda();net.center.copy_(center);net.scale.copy_(scale)
            opt=torch.optim.AdamW(net.parameters(),lr=.0003)
            for step in range(1,24001):
                if layouts==192:
                    x,adj,y,_,_,tables=packs[0]
                    idx=np.concatenate([draw(rng,*table,16) for table in tables])
                    xb,ab,target=x[idx],adj[idx],y[idx]
                else:
                    xs=[];adjs=[];ys=[]
                    for j,(x,adj,y,_,_,tables) in enumerate(packs):
                        draws=6 if j==(step-1)%3 else 5
                        idx=np.concatenate([draw(rng,*table,draws) for table in tables])
                        pad=max_edges-x.shape[1]
                        xs.append(F.pad(x[idx],(0,0,0,pad)))
                        adjs.append(F.pad(adj[idx],(0,pad,0,pad)))
                        ys.append(F.pad(y[idx],(0,pad),value=-1))
                    xb,ab,target=torch.cat(xs),torch.cat(adjs),torch.cat(ys)
                valid=target>=0
                pred=net(xb,ab);error=F.binary_cross_entropy_with_logits(pred,target.clamp_min(0),reduction='none')
                loss=((error*valid).sum(1)/valid.sum(1)).mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%1000==0:
                    assert torch.isfinite(loss)
                    print('scaling_step',(2*s+a)*24000+step,s,layouts,float(loss.detach()),flush=True)
                if step in (8000,24000):save(out/f'{s}-{layouts}-{step}.pt',net.state_dict())
                if step==24000:
                    save(continuation,dict(step=step,optimizer=opt.state_dict(),numpy_rng=rng.bit_generator.state,
                                           cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','train'));p.add_argument('root',type=Path);p.add_argument('out',type=Path,nargs='?');a=p.parse_args()
    if a.mode=='prepare':prepare(a.root)
    else:train(a.root,a.out)
