"""Compare data volume and training duration with contact-only supervision."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from dense_motion.passive_contact_fit import PassiveReader,save,verify

PANELS=(509,511,512)


def prepare(root):
    home=root.parent;dest=root/'upload';dest.mkdir(parents=True,exist_ok=True)
    audit={str(p):json.loads((home/f'contact-passive-{p}/quality.json').read_text())['seeds'] for p in PANELS}
    assert all(m['qualified'] for bank in audit.values() for m in bank.values())
    for s in (0,1):
        xs=[];ys=[];tables=[];counts=[];offset=0
        for panel in PANELS:
            bank=home/f'contact-passive-{panel}'
            lockpath=Path(__file__).with_name('contact-passive-lock.json') if panel==509 else bank/'bank-lock.json'
            file=bank/'upload'/f'{s}.npz'
            assert hashlib.sha256(file.read_bytes()).hexdigest()==json.loads(lockpath.read_text())[file.name]
            with np.load(file) as z:
                x=z['x'];y=z['y'][:,0];table=z['table'];count=z['count']
            actual=np.concatenate([row[:num] for row,num in zip(table,count)])
            np.testing.assert_array_equal(np.sort(actual),np.arange(len(x)))
            xs.append(x);ys.append(y);counts.append(count);tables.append(table+offset);offset+=len(x)
        width=max(t.shape[1] for t in tables)
        table=np.concatenate([np.pad(t,((0,0),(0,width-t.shape[1]))) for t in tables])
        archive=torch.load(home/'contact-passive-509/results'/f'{s}-contact-8000.pt',weights_only=True,map_location='cpu')
        np.savez_compressed(dest/f'{s}.npz',x=np.concatenate(xs),y=np.concatenate(ys),table=table,count=np.concatenate(counts),
                            original=len(counts[0]),center=archive['center'].numpy(),scale=archive['scale'].numpy())
    lock={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.glob('*.npz'))}
    Path(__file__).with_name('passive-scale-lock.json').write_text(json.dumps(lock,indent=2)+'\n')
    (root/'quality.json').write_text(json.dumps(audit,indent=2)+'\n')


def train(root,out):
    verify(root,'passive-scale-lock.json');out.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        with np.load(root/f'{s}.npz') as z:
            x=torch.from_numpy(z['x']).cuda();y=torch.from_numpy(z['y']).cuda()
            count=z['count'];table=z['table'];small=int(z['original'])
            center=torch.from_numpy(z['center']).cuda();scale=torch.from_numpy(z['scale']).cuda()
        for a,(size,n) in enumerate(((96,small),(288,len(count)))):
            if (out/f'{s}-{size}-24000.pt').exists():continue
            torch.manual_seed(509710+s);rng=np.random.default_rng(509711+s)
            net=PassiveReader(x.shape[1]).cuda();net.center.copy_(center);net.scale.copy_(scale)
            opt=torch.optim.AdamW(net.parameters(),lr=.0003)
            for step in range(1,24001):
                layouts=rng.integers(n,size=96);idx=table[layouts,rng.integers(count[layouts])]
                loss=nn.functional.binary_cross_entropy_with_logits(net(x[idx]),y[idx])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%1000==0:
                    assert torch.isfinite(loss)
                    print('passive_layout_step',(s*2+a)*24000+step,s,size,float(loss.detach()),flush=True)
                if step in (8000,24000):save(out/f'{s}-{size}-{step}.pt',net.state_dict())


def assess(root,weights):
    from dense_motion.passive_contact_score import evaluate,load_reader
    held=root.parent/'contact-passive-513';names=['archived','small8','large8','small24','large24'];models={};replay={}
    for s in (0,1):
        models[s,'archived']=load_reader(root.parent/'contact-passive-509/results'/f'{s}-contact-8000.pt')
        for a,n,k in [('small8',96,8000),('large8',288,8000),('small24',96,24000),('large24',288,24000)]:
            models[s,a]=load_reader(weights/f'{s}-{n}-{k}.pt')
        original=models[s,'archived'].state_dict()
        replay[s]=max(float((v-original[k]).abs().max()) for k,v in models[s,'small8'].state_dict().items())
    out,data,known,failed,iv=evaluate(held,models,names,513,root)
    comp={};absolute={};gates={}
    contrasts=[('size8','large8','small8'),('size24','large24','small24'),('updates96','small24','small8'),
               ('updates288','large24','large8'),('equal_examples_per_layout','large24','small8')]
    for s in (0,1):
        # The archived reader supplies the registered control if its replay differs.
        for name,a,b in contrasts:
            if b=='small8' and replay[s]!=0:b='archived'
            vals=[]
            for q in (0,1):
                k=f'{s}_{q}_'
                d=np.array(data[k+a])[:,0]-np.array(data[k+b])[:,0]
                comp[k+name]=iv(d);vals.append(comp[k+name])
            gates[f'{s}_{name}']=bool(np.mean(known)>=.95 and vals[1][0]>=6/64 and vals[1][1]>0 and vals[0][0]>=-3/64)
        absolute[s]={a:bool(np.mean(known)>=.95 and min(out[f'{s}_{q}_{a}']['complete'][0] for q in (0,1))>=.75) for a in names}
    (root/'final.json').write_text(json.dumps(dict(layouts=64,verified=sum(known),replay_max_weight_error=replay,
            failures=[p.stem for p in failed],systems=out,comparisons=comp,gates=gates,absolute=absolute),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','train','assess']);p.add_argument('root',type=Path);p.add_argument('extra',type=Path,nargs='?')
    a=p.parse_args()
    if a.mode=='prepare':prepare(a.root)
    elif a.mode=='train':train(a.root,a.extra)
    else:assess(a.root,a.extra)
