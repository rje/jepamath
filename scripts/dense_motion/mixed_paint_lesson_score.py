"""Require mixed-paint membership, uniform-paint retention and physically hidden quantity transfer."""
from pathlib import Path
from itertools import product
import argparse
import json
import numpy as np
import torch
from dense_motion.mixed_paint_lesson_fit import ARMS
from dense_motion.appearance_lesson_fit import model
from dense_motion.painted_appearance_score import networks as original, run
from dense_motion.mixed_paint_parts import evaluate as branch
from dense_motion.mixed_paint_score import summarize as branch_summary
from dense_motion.covered_memory_score import score,draws,describe
from dense_motion.chain_length_score import batch_scores,patch_scores,read
from dense_motion.conditional_image_score import physical_queries
from dense_motion.five_cap_transfer import counts

PAINTS=('familiar','blue','mixed','inverse')


def networks(root,s,finished):
    det,mot,_=original(root.parent/'painted-appearance',s,False)
    paths=({f'{a}-{step}':root/'results'/f'{s}-{a}-{step}.pt' for a,step in product(ARMS,(2000,8000))} if finished
           else {'start':root.parent/'painted-appearance/results'/f'{s}-varied-8000.pt'})
    apps={}
    for arm,path in paths.items():
        net=model().eval();net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'));apps[arm]=net
    return det,mot,apps


def evaluate(root,kind,c,finished):
    if kind=='memory':
        run(root,kind,c,finished,networks,PAINTS)
    else:
        branch(root/'branches',c,finished,[networks(root,s,finished) for s in (0,1)])


def summarize(root,finished):
    arms=['start']+([f'{a}-{k}' for a,k in product(ARMS,(2000,8000))] if finished else [])
    tag='final' if finished else 'baseline';folder=root/'branches'
    branch_summary(folder,finished,panel=461,terminal_arms=('uniform-8000','mixed-8000'))
    branch_result=json.loads((folder/f'{tag}.json').read_text())
    raw=np.load(folder/f'{tag}-layouts.npz');rd=draws(4,16,461231)
    effect={};gates={};mem={};vis={}
    for p,a in product(PAINTS,arms):
        f=root/'scores/memory'/f'{p}-{a}';score(f,462,root.parent)
        mem[p+'_'+a]=json.loads((f/'summary.json').read_text())
        mz=np.load(f/'layouts.npz')
        for s in (0,1):
            b=np.zeros((64,3))
            for q,k in product((0,1),(1,2,3)):
                y=mz[f'{q}_{s}_{k}_learned'].reshape(32,-1,2)
                b[q::2,k-1]=(abs(y-[k+1,k+2])<.5).all(2).mean(1)
            vis[f'{p}_{s}_{a}']=b.mean(1)
            gates[f'{p}_{s}_{a}']=sum(v for k,v in mem[p+'_'+a]['gates'].items() if k.split('_')[1]==str(s))
    for s in (0,1):
        for a in arms:
            effect[f'{s}_{a}_mixed_memory']=describe(.5*(vis[f'mixed_{s}_{a}']+vis[f'inverse_{s}_{a}']),rd)
        if not finished:continue
        for a in ('uniform-8000','mixed-8000'):
            mean=np.mean([raw[f'{s}_{t}_{a}_complete'][:,2:].mean(1) for t in (0,1)],axis=0)
            effect[f'{s}_{a}_complete']=describe(mean,rd)
            if a=='uniform-8000':control=mean
            else:
                d=effect[f'{s}_gain']=describe(mean-control,rd)
                gates[f'{s}_primary']=bool(d[0]>=.10 and d[1]>0 and mean.mean()>=.75)
            for t in (0,1):
                before=raw[f'{s}_{t}_start_complete'][:,:2].mean(1);after=raw[f'{s}_{t}_{a}_complete'][:,:2].mean(1)
                key=f'{s}_{t}_{a}_retention';effect[key]=describe(after-before,rd);gates[key]=bool(effect[key][0]>=-.05)
        gates[f'{s}_all_memory']=all(gates[f'{p}_{s}_mixed-8000']==6 for p in PAINTS)
    (root/f'{tag}.json').write_text(json.dumps(dict(branches=branch_result,memory=mem,effects=effect,gates=gates),indent=2)+'\n')


@torch.inference_mode()
def retention(root):
    prior=np.load(root.parent/'painted-appearance/retention-layouts.npz');out={};rd=draws(4,16,460519)
    for s in (0,1):
        _,mot,apps=networks(root,s,True)
        for family,folder in [('query','departure-forecast'),('length','five-cap-transfer')]:
            b=read(root.parent/folder/'held',s);m=batch_scores(mot,b['x'])<.5
            for arm,app in apps.items():
                if arm.endswith('2000'):continue
                vote=m&(patch_scores(app,b['patch'],'full')<.5)
                if family=='query':
                    exact,_=physical_queries(b,vote)
                    cases={(q,g):exact[:,q,g].all((1,2)) for q,g in product((0,1),range(5))}
                else:
                    cases={}
                    for key,obs in counts(b,vote).items():
                        truth=1+np.array([i.bit_count() for i in range(obs.shape[1])]);cases[key]=(obs==truth).all(1)
                for case,hit in cases.items():
                    k='_'.join(map(str,(s,family,*case)));out[k+'_'+arm]={}
                    for ref in ('start','varied-8000'):out[k+'_'+arm][ref]=describe(hit.astype(float)-prior[k+'_'+ref],rd)
    (root/'retention.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--kind',choices=('memory','branches','retention'));p.add_argument('--cell',type=int);p.add_argument('--finished',action='store_true');a=p.parse_args()
    if a.kind=='retention':retention(a.root)
    elif a.cell is None:summarize(a.root,a.finished)
    else:evaluate(a.root,a.kind,a.cell,a.finished)
