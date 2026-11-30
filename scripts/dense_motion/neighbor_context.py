"""Matched edge readers with or without the movements of neighboring visible parts."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dense_motion.passive_contact_fit import save,verify

LOCK='neighbor-context-lock.json'
MOTIONS=('radial','lateral')


def adjacency(pairs):
    """For each edge endpoint identify every other edge incident on it."""
    if not len(pairs):
        return np.zeros((2,0,0),bool)
    match=(pairs.T[:,:,None,None]==pairs[None,None,:,:]).any(-1)
    return match & ~np.eye(len(pairs),dtype=bool)[None]


class Reader(nn.Module):
    def __init__(self,width,context):
        super().__init__()
        self.context=context
        self.register_buffer('center',torch.zeros(width))
        self.register_buffer('scale',torch.ones(width))
        self.embed=nn.Sequential(nn.Linear(width,64),nn.SiLU())
        self.output=nn.Sequential(nn.Linear(194,64),nn.SiLU(),nn.Linear(64,1))

    def forward(self,x,adj):
        h=self.embed((x-self.center)/self.scale)
        deg=adj.sum(-1)
        if self.context:
            neighbor=(adj@h.unsqueeze(1))/deg.clamp_min(1).unsqueeze(-1)
        else:
            neighbor=(deg>0).unsqueeze(-1)*h.unsqueeze(1)
        left,right=neighbor.unbind(1)
        a,b=deg.unbind(1)
        observed=torch.cat((h,left+right,(left-right).abs(),(a+b).unsqueeze(-1),(a-b).abs().unsqueeze(-1)),-1)
        return self.output(observed).squeeze(-1)


def prepare(root,panels=(509,511),*,upload=None,quality_path=None,lock_name=LOCK):
    from dense_motion.localized_probes import read
    from dense_motion.learn_directional_motion import features
    home=root.parent
    upload=root/'upload' if upload is None else upload
    quality_path=root/'quality.json' if quality_path is None else quality_path
    upload.mkdir(exist_ok=True)
    quality={};banks=[[],[]]
    for panel in panels:
        source='selected-lesson' if panel==509 else ('stopping' if panel==511 else 'data-scaling')
        counts=np.zeros((2,2,3),int)
        mixed=np.zeros(2,int);neighbors=[set(),set()];verified=0
        for cell,rank in np.ndindex(4,24):
            ident=panel*1000000+cell*200000+rank*1000
            paths=[home/f'{source}-{panel}-{m}'/f'{ident}.pkl.gz' for m in MOTIONS]
            if not all(p.exists() for p in paths):
                assert all(p.exists() or p.with_name(f'{ident}.rejected').exists() for p in paths)
                continue
            movies=list(map(read,paths))
            assert movies[0]['starts']==movies[1]['starts'] and movies[0]['scale_choices']==movies[1]['scale_choices']
            assert movies[0]['pixels'].keys()==movies[1]['pixels'].keys()
            for key,pixels in movies[0]['pixels'].items():
                np.testing.assert_array_equal(pixels,movies[1]['pixels'][key])
            rows=[m['rows'] for m in movies]
            assert rows[0].keys()==rows[1].keys()
            if any((r['tr']<0).any() or not np.array_equal(r['tr'],rows[1][key]['tr']) or
                   not np.array_equal(r['tr'],rows[0][key[0],1-key[1],*key[2:]]['tr']) for key,r in rows[0].items()):
                continue
            verified+=1
            for m,bank in enumerate(rows):
                for key,r in bank.items():
                    s=key[0];ok=np.isfinite(r['y'])
                    if not ok.any():continue
                    x=features(r);pairs=r['pair'];assert np.isfinite(x).all()
                    adj=adjacency(pairs);y=np.where(ok,1-r['y'],-1).astype(np.float32)
                    assert np.isin(y,[-1,0,1]).all()
                    if (adj.any((0,2))&ok).any():neighbors[s].add(ident)
                    mixed[s]+=len(np.unique(y[ok]))==2
                    for label in (0,1):
                        support=y==label;known=support&r['known']
                        counts[s,label]+=[support.sum(),known.sum(),(known&((~r['target'])==label)).sum()]
                    banks[s].append((panel,m,ident,x,adj,y))
        gates=[]
        for s in (0,1):
            gates.append(bool(verified>=90 and (counts[s,:,1]>=100).all() and
                              (counts[s,:,2]>=.97*counts[s,:,1]).all() and mixed[s]>=1000 and len(neighbors[s])>=80))
        quality[panel]=dict(verified=verified,counts=counts.tolist(),mixed_queries=mixed.tolist(),
                            layouts_with_neighbors=[len(v) for v in neighbors],seed_gates=gates)
    quality_path.write_text(json.dumps(quality,indent=2)+'\n')
    if not all(all(v['seed_gates']) for v in quality.values()):return False
    for s,bank in enumerate(banks):
        width=bank[0][3].shape[-1];n=len(bank);edges=max(len(v[3]) for v in bank)
        x=np.zeros((n,edges,width),np.float32);a=np.zeros((n,2,edges,edges),bool);y=np.full((n,edges),-1,np.float32)
        lookup=defaultdict(lambda:defaultdict(list))
        for i,(panel,m,ident,vec,adj,label) in enumerate(bank):
            e=len(vec);x[i,:e]=vec;a[i,:,:e,:e]=adj;y[i,:e]=label
            lookup[panel,m][ident].append(i)
        tables={}
        for j,group in enumerate(sorted(lookup)):
            lists=list(lookup[group].values());count=np.array(list(map(len,lists)))
            table=np.zeros((len(lists),max(count)),np.int32)
            for k,indices in enumerate(lists):table[k,:len(indices)]=indices
            tables[f'table{j}']=table;tables[f'count{j}']=count
        with np.load(home/'selected-contact-lessons/upload'/f'{s}.npz') as norm:
            np.savez_compressed(upload/f'{s}.npz',x=x,adj=a,y=y,center=norm['center'],scale=norm['scale'],**tables)
    lock={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in upload.glob('*.npz')}
    assert len(lock)==2
    if lock_name is not None:
        Path(__file__).with_name(lock_name).write_text(json.dumps(lock,indent=2)+'\n')
    return True


def train(data,out):
    from dense_motion.extra_removal_fit import draw
    verify(data,LOCK);out.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        with np.load(data/f'{s}.npz') as pack:
            x,adj,y,center,scale=[torch.from_numpy(pack[k]).cuda() for k in ('x','adj','y','center','scale')]
            tables=[(pack[f'table{j}'],pack[f'count{j}']) for j in range(4)]
        adj=adj.float()
        for j,name in enumerate(('local','context')):
            path=out/f'{s}-{name}.pt'
            if path.exists():continue
            torch.manual_seed(526100+s);rng=np.random.default_rng(526200+s)
            net=Reader(len(center),name=='context').cuda()
            net.center.copy_(center);net.scale.copy_(scale)
            opt=torch.optim.AdamW(net.parameters(),lr=.0003)
            for step in range(1,8001):
                idx=np.concatenate([draw(rng,*table,16) for table in tables])
                pred=net(x[idx],adj[idx]);target=y[idx];valid=target>=0
                error=F.binary_cross_entropy_with_logits(pred,target.clamp_min(0),reduction='none')
                loss=((error*valid).sum(1)/valid.sum(1)).mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%1000==0:
                    assert torch.isfinite(loss)
                    print('context_step',(2*s+j)*8000+step,s,name,float(loss.detach()),flush=True)
            save(path,net.state_dict())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('train','prepare'));p.add_argument('root',type=Path);p.add_argument('out',type=Path,nargs='?')
    a=p.parse_args()
    if a.mode=='prepare':prepare(a.root)
    else:train(a.root,a.out)
