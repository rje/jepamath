"""Test scale and optimization on the frozen two-direction contact curriculum."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from dense_motion.passive_contact_fit import PassiveReader,save,verify

PANELS=(509,511,512)
LOCK='directional-scale-lock.json'


def prepare(root):
    from dense_motion.learn_directional_motion import prepare as build
    dest=root/'upload';dest.mkdir(parents=True,exist_ok=True);banks={509:root.parent/'directional-lesson-517'}
    for p in PANELS[1:]:
        banks[p]=root.parent/f'directional-training-{p}'
        build(banks[p],p)
    audit={p:json.loads((bank/'quality.json').read_text()) for p,bank in banks.items()}
    assert all(v['qualified'] for q in audit.values() for v in q.values())
    for s in (0,1):
        xs=[];ys=[];tables=[];counts=[];offset=0
        for p,bank in banks.items():
            lock=Path(__file__).with_name('directional-motion-lock.json') if p==509 else bank/'bank-lock.json'
            file=bank/'upload'/f'{s}.npz'
            assert hashlib.sha256(file.read_bytes()).hexdigest()==json.loads(lock.read_text())[file.name]
            with np.load(file) as z:
                x=z['x'];y=z['y'];table=z['table'];count=z['count']
                if p==509:center=z['center'];scale=z['scale']
            ix=np.concatenate([row[:n] for row,n in zip(table,count)])
            np.testing.assert_array_equal(np.sort(ix),np.arange(len(x)))
            xs.append(x);ys.append(y);counts.append(count);tables.append(table+offset);offset+=len(x)
        width=max(t.shape[1] for t in tables)
        lookup=np.concatenate([np.pad(t,((0,0),(0,width-t.shape[1]))) for t in tables])
        np.savez_compressed(dest/f'{s}.npz',x=np.concatenate(xs),y=np.concatenate(ys),table=lookup,count=np.concatenate(counts),
                            original=len(counts[0]),center=center,scale=scale)
    (root/'quality.json').write_text(json.dumps(audit,indent=2)+'\n')
    lock={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.glob('*.npz'))}
    Path(__file__).with_name(LOCK).write_text(json.dumps(lock,indent=2)+'\n')


def train(root,out):
    verify(root,LOCK);out.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        with np.load(root/f'{s}.npz') as z:
            x=torch.from_numpy(z['x']).cuda();y=torch.from_numpy(z['y']).cuda()
            center=torch.from_numpy(z['center']).cuda();scale=torch.from_numpy(z['scale']).cuda()
            table=z['table'];count=z['count'];small=int(z['original'])
        for j,(size,n) in enumerate([(96,small),(288,len(count))]):
            if (out/f'{s}-{size}-24000.pt').exists():continue
            torch.manual_seed(517100+s);rng=np.random.default_rng(517201+s)
            net=PassiveReader(len(center)).cuda();net.center.copy_(center);net.scale.copy_(scale)
            opt=torch.optim.AdamW(net.parameters(),lr=.0003)
            for step in range(1,24001):
                layouts=rng.integers(n,size=96);idx=table[layouts,rng.integers(count[layouts])]
                direction=rng.permutation(np.repeat([0,1],48))
                loss=nn.functional.binary_cross_entropy_with_logits(net(x[idx,direction]),y[idx])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%1000==0:
                    assert torch.isfinite(loss)
                    print('directional_scale_step',(s*2+j)*24000+step,s,size,float(loss.detach()),flush=True)
                if step in (8000,24000):save(out/f'{s}-{size}-{step}.pt',net.state_dict())


def assess(root,weights):
    from dense_motion.unseen_separation_angles import evaluate_regimes,REGIMES
    from dense_motion.passive_contact_score import load_reader
    names=('archive','small8','small24','large8','large24');models={};replay={}
    for s in (0,1):
        base=load_reader(root.parent/'directional-lesson-517/results'/f'{s}-mixed_vector-8000.pt');models[s,'archive']=base
        for a,n,k in [('small8',96,8000),('small24',96,24000),('large8',288,8000),('large24',288,24000)]:
            models[s,a]=load_reader(weights/f'{s}-{n}-{k}.pt')
        replay[s]=max(float((v-models[s,'small8'].state_dict()[key]).abs().max()) for key,v in base.state_dict().items())
    systems,vals,iv,matched=evaluate_regimes(root,519,models,names)
    eligible=all(r['verified']>=.95*64 for r in systems.values());comparisons={};gates={}
    for s in (0,1):
        original='archive' if replay[s] else 'small8'
        for label,a,b in [('size8','large8',original),('size24','large24','small24'),('updates96','small24',original),('updates288','large24','large8'),('equal_per_layout','large24',original)]:
            for q in (0,1):
                k=f'{s}_{q}_';d={m:vals[m][k+a]-vals[m][k+b] for m in REGIMES}
                st={m:iv(v) for m,v in d.items()};st['oblique_mean']=iv((d['plus']+d['minus'])/2);comparisons[k+label]=st
                if q==1:gates[f'{s}_{label}']=bool(eligible and st['lateral'][0]>=6/64 and st['lateral'][1]>0 and st['radial'][0]>=-3/64)
    absolute={a:bool(eligible and min(systems[m]['systems'][f'{s}_{q}_{a}']['complete'][0] for m in REGIMES for s,q in np.ndindex(2,2))>=.75) for a in names}
    (root/'final.json').write_text(json.dumps(dict(results=systems,matched_starts=matched,replay=replay,comparisons=comparisons,gates=gates,absolute=absolute),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','train','check','assess']);p.add_argument('root',type=Path);p.add_argument('extra',nargs='?');a=p.parse_args()
    if a.mode=='prepare':prepare(a.root)
    elif a.mode=='check':
        from dense_motion.unseen_separation_angles import check
        check(a.root,int(a.extra),519)
    elif a.mode=='train':train(a.root,Path(a.extra))
    else:assess(a.root,Path(a.extra))
