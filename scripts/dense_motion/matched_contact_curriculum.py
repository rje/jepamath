"""Contrast passive recordings with the same visible start pair and opposite contact outcomes."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn

from dense_motion.passive_contact_fit import PassiveReader,save,verify

ARMS=('sample','rotated','matched')


def prepare(root):
    from dense_motion.passive_contact_data import prepare as index_bank
    dest=root/'upload';dest.mkdir(parents=True,exist_ok=True);support={}
    panels=(509,511,512)
    for panel in panels:
        index_bank(root.parent/f'contact-passive-{panel}',panel,pair_keys=root)
    for s in (0,1):
        meta=np.concatenate([np.load(root/f'{p}-{s}.npy') for p in panels])
        with np.load(root.parent/f'passive-scale-513/upload/{s}.npz') as z:
            x=z['x'];y=z['y']
        assert len(meta)==len(y)
        groups=defaultdict(lambda:defaultdict(list))
        for j,(ident,q,t,d,w,a,b) in enumerate(meta):
            groups[ident,q,t,d,a,b][w].append(j)
        by_layout=defaultdict(list);identical=0
        for key,worlds in groups.items():
            good=np.array([js[0] for js in worlds.values() if len(js)==1],dtype=int)
            for pos in good[y[good]==1]:
                for neg in good[y[good]==0]:
                    by_layout[key[0]].append((pos,neg))
                    identical+=int(np.array_equal(x[pos],x[neg]))
        ids=sorted(by_layout);count=np.array([len(by_layout[i]) for i in ids])
        assert len(ids)==len(set(meta[:,0]))
        table=np.zeros((len(ids),max(count),2),dtype=np.int32)
        for i,ident in enumerate(ids):table[i,:count[i]]=by_layout[ident]
        np.savez_compressed(dest/f'{s}.npz',table=table,count=count)
        support[s]=dict(layouts=len(ids),comparisons=int(count.sum()),identical_features=identical)
    lock={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.glob('*.npz'))}
    Path(__file__).with_name('matched-contact-lock.json').write_text(json.dumps(lock,indent=2)+'\n')
    (root/'quality.json').write_text(json.dumps(support,indent=2)+'\n')


def train(data,out):
    verify(data/'base','passive-scale-lock.json');verify(data/'pairs','matched-contact-lock.json')
    out.mkdir(parents=True,exist_ok=True)
    for s in (0,1):
        with np.load(data/'base'/f'{s}.npz') as z:
            x=torch.from_numpy(z['x']).cuda();y=torch.from_numpy(z['y']).cuda()
            count=z['count'];table=z['table']
            center=torch.from_numpy(z['center']).cuda();scale=torch.from_numpy(z['scale']).cuda()
        with np.load(data/'pairs'/f'{s}.npz') as z:
            pairs=z['table'];length=z['count']
        for j,arm in enumerate(ARMS):
            path=out/f'{s}-{arm}-8000.pt'
            if path.exists():continue
            torch.manual_seed(509710+s);rng=np.random.default_rng(515011+s)
            net=PassiveReader(x.shape[1]).cuda();net.center.copy_(center);net.scale.copy_(scale)
            opt=torch.optim.AdamW(net.parameters(),lr=.0003);coincident=0
            for step in range(1,8001):
                lay=rng.integers(len(count),size=48);base=table[lay,rng.integers(count[lay])]
                lay=rng.integers(len(length),size=24);pos,neg=pairs[lay,rng.integers(length[lay])].T
                coincident+=int((lay==np.roll(lay,1)).sum())
                indices=np.concatenate((base,pos,neg));score=net(x[indices])
                loss=nn.functional.binary_cross_entropy_with_logits(score,y[indices])
                if arm!='sample':
                    negative=score[72:] if arm=='matched' else score[72:].roll(1)
                    loss=loss+.5*nn.functional.softplus(negative-score[48:72]).mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%1000==0:
                    assert torch.isfinite(loss)
                    print('matched_step',(s*3+j)*8000+step,s,arm,float(loss.detach()),coincident,flush=True)
            save(path,net.state_dict())
            (out/f'{s}-{arm}-draws.json').write_text(json.dumps(dict(coincident_layouts=coincident,comparisons=24*8000)))


def assess(root,weights):
    from dense_motion.passive_contact_score import evaluate,load_reader
    names=('original','calibrated',*ARMS);models={}
    thresholds=json.loads((root.parent/'passive-join-threshold/thresholds.json').read_text())['logits']
    assert thresholds==[2.,1.]
    for s in (0,1):
        models[s,'original']=load_reader(root.parent/'passive-scale-513/results'/f'{s}-288-8000.pt')
        models[s,'calibrated']=lambda x,net=models[s,'original'],cut=thresholds[s]:net(x)-cut
        for arm in ARMS:models[s,arm]=load_reader(weights/f'{s}-{arm}-8000.pt')
    score,raw,known,failed,iv=evaluate(root.parent/'contact-passive-515',models,names,515,root)
    comparisons={};gates={};absolute={}
    for s in (0,1):
        for a,b in [('matched','rotated'),('matched','sample'),('matched','original'),('sample','original'),('rotated','sample')]:
            vals=[]
            for q in (0,1):
                k=f'{s}_{q}_';d=np.array(raw[k+a])[:,0]-np.array(raw[k+b])[:,0]
                vals.append(iv(d));comparisons[k+a+'_'+b]=vals[-1]
            gates[f'{s}_{a}_{b}']=bool(np.mean(known)>=.95 and vals[1][0]>=6/64 and vals[1][1]>0 and vals[0][0]>=-3/64)
        absolute[s]={a:bool(np.mean(known)>=.95 and min(score[f'{s}_{q}_{a}']['complete'][0] for q in (0,1))>=.75) for a in names}
    (root/'final.json').write_text(json.dumps(dict(verified=sum(known),failed=[p.stem for p in failed],systems=score,comparisons=comparisons,gates=gates,absolute=absolute),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','train','assess']);p.add_argument('root',type=Path);p.add_argument('extra',type=Path,nargs='?')
    a=p.parse_args()
    if a.mode=='prepare':prepare(a.root)
    elif a.mode=='train':train(a.root,a.extra)
    else:assess(a.root,a.extra)
