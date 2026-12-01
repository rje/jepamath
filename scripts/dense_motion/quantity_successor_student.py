"""Train an action-conditioned student from the visual consequences of single-object removal."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dense_motion.quantity_operator_fit import AffineUpdate


def prepare(root):
    home=root.parent;full=home/'quantity-successor-source';reduced=home/'quantity-successor-reduced'
    assert json.loads((reduced/'source-check.json').read_text())['qualified']
    pairs=json.loads((reduced/'admission.json').read_text())['ids']
    inputs=[]
    for directory in (full,reduced):
        mem=[]
        for ids in pairs:
            row=[]
            for ident in ids:
                with np.load(directory/'features'/f'{ident}.npz') as z:
                    row.append(z['emb'][:,0])
            average=np.mean(row,0)
            mem.extend([average[rank::2] for rank in range(2)])
        inputs.append(np.array(mem))
    orig,removed=inputs
    cells=np.repeat([ids[0]%1000000//10000 for ids in pairs],2)
    matches=np.argwhere(cells[:,None]!=cells)
    q,a=matches.T
    teachers=[]
    for query,choices in ((removed,orig),(orig,orig),(orig,removed)):
        dist=((query[q,1:3,None]-choices[a,None])**2).sum(-1)
        assert np.all((dist==dist.min(2,keepdims=True)).sum(2)==1)
        teachers.append(dist.argmin(2))
    label=np.stack(teachers,axis=2)
    with np.load(home/'quantity-physical-operator/upload/operator.npz') as z:events=z['events']
    dest=root/'upload';dest.mkdir(parents=True,exist_ok=True)
    p=dest/'student.npz'
    np.savez_compressed(p,stock=orig.astype('f'),matches=matches,labels=label,events=events)
    digest=hashlib.sha256(p.read_bytes()).hexdigest()
    Path(__file__).with_name('quantity-student-lock.json').write_text(json.dumps({'student.npz':digest})+'\n')
    (root/'preflight.json').write_text(json.dumps(dict(qualified=True,layouts=2*len(pairs),lessons=len(orig),pairs=len(matches),events=len(events),source_maximum=5,sha256=digest),indent=2)+'\n')


def mixed_movies(pool_file, draws, bank, e, match, labels, seed):
    expected=json.loads(Path(__file__).with_name('quantity-worked-lock.json').read_text())
    assert hashlib.sha256(pool_file.read_bytes()).hexdigest()==expected[pool_file.name]
    device=bank.device
    with np.load(pool_file) as z:
        cells=z['cells']
        pools=np.zeros((4,4,len(z['0_1'])),int)
        for a,b in np.ndindex(4,4):
            if a!=b:pools[a,b]=z[f'{a}_{b}']
    question,_,film,action,_=draws
    movie=e[film,action]
    rng=np.random.default_rng(73630+seed)
    mixed=np.argsort(rng.random(tuple(film.shape)),axis=1)[:,:film.shape[1]//2]
    rows=np.arange(len(mixed))[:,None]
    src,dst=cells[match[question].cpu().numpy()[rows,mixed]].transpose(2,0,1)
    pair=pools[src,dst,rng.integers(pools.shape[-1],size=mixed.shape)]
    rank=torch.as_tensor(rng.integers(2,size=mixed.shape),device=device)
    ri=torch.as_tensor(rows,device=device);mi=torch.as_tensor(mixed,device=device)
    pair=torch.as_tensor(pair,device=device)
    source,target=match[pair].unbind(-1)
    chosen=labels[pair,rank,action[ri,mi],seed]
    movie[ri,mi]=torch.stack((bank[source,rank+1],bank[target,chosen]),dim=-2)
    return movie


def fit(data,out,worked=False,exact=False,visual_code=False,ending_only=False):
    path=data/'student.npz'
    lock='quantity-exact-lock.json' if exact else 'quantity-student-lock.json'
    if visual_code:lock='quantity-visual-code-lock.json'
    expected=json.loads(Path(__file__).with_name(lock).read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected[path.name]
    with np.load(path) as z:
        stock,match,label,events=[torch.from_numpy(z[k]).cuda() for k in ('stock','matches','labels','events')]
    out.mkdir(exist_ok=True,parents=True)
    batch=torch.arange(64,device='cuda')
    for seed in (0,1):
        bank=stock[:,:,seed]
        e=events[:,:,:,seed]
        rng=np.random.default_rng(70010+seed)
        draws=[torch.as_tensor(rng.integers(n,size=(10000,64)),device='cuda') for n in (len(match),2,len(e),3,3)]
        mixture=mixed_movies(data/'demo-pools.npz',draws,bank,e,match,label,seed) if worked else None
        temp=(bank[:,1:]-bank[:,:-1]).square().sum(-1).median().clamp_min(1e-10)
        for arm_no,arm in enumerate(('proper','shuffled')):
            file=out/f'{seed}-{arm}.pt'
            if file.exists():continue
            torch.manual_seed(70021+seed)
            model=AffineUpdate().cuda()
            model.calibrate(e if mixture is None else mixture,bank,bank[:,1:3].flatten(0,1))
            opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
            for step,(i,j,film,act,rotation) in enumerate(zip(*draws,strict=True),1):
                query,candidate=match[i].T
                target_action=act if arm=='proper' else (act+rotation)%3
                index=label[i,j,target_action,seed]
                options=bank[candidate]
                movie=e[film,act] if mixture is None else mixture[step-1]
                pred=model(movie[:,0],movie[:,1],bank[query,j+1])
                squared=(pred[:,None]-options).square().sum(-1)/temp
                ending_loss=squared[batch,index].mean()
                loss=ending_loss if ending_only else F.cross_entropy(-squared,index)+ending_loss
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%500==0:
                    assert torch.isfinite(loss)
                    print('operator_step',(2*seed+arm_no)*10000+step,float(loss.detach()),flush=True)
            tmp=file.with_suffix('.tmp')
            torch.save(model.cpu().state_dict(),tmp);tmp.replace(file)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--worked',action='store_true')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--exact',action='store_true')
    mode.add_argument('--visual-code',action='store_true')
    p.add_argument('--ending-only',action='store_true')
    args=p.parse_args()
    if args.out:fit(args.path,args.out,args.worked,args.exact,args.visual_code,args.ending_only)
    else:prepare(args.path.resolve())
