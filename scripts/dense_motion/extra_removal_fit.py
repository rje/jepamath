"""Train the same passive reader with movement-specific filmed removal lessons."""
import argparse,hashlib,json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dense_motion.passive_contact_fit import PassiveReader,save,verify

LOCK='extra-removal-lock.json'


def prepare(root):
    from dense_motion.learn_directional_motion import indexed,features
    from dense_motion.passive_contact_data import read
    from dense_motion.selected_contact_lessons import folder
    home=root.parent
    quality=json.loads((root/'qualification.json').read_text())
    assert quality['qualifies']
    cuts=json.loads((home/'contact-unscreened-507/first-cuts.json').read_text())['all']
    rng=np.random.default_rng(522115)
    banks=defaultdict(list)
    for cell,rank in np.ndindex(4,24):
        ident=509000000+cell*200000+rank*1000;name=f'{ident}.pkl.gz'
        a,b,(_,teacher)=[read(folder(home,arm)/name) for arm in ('radial','lateral','touch')]
        retained=defaultdict(list);extra=defaultdict(list)
        sign=(-1,1)[(rank+cell)%2]
        for key in sorted(a['rows']):
            s,q,t,d,w=key
            inds=[indexed(movie,teacher,cuts,sign,key)[0] for movie in (a,b)]
            common=sorted(inds[0].keys() & inds[1].keys())
            for m,movie in enumerate((a,b)):
                r=movie['rows'][key];x=features(r)
                used=set()
                for pair in common:
                    i,y,_=inds[m][pair];used.add(i)
                    retained[s,m,q,t,d,y].append(x[i])
                for i in np.flatnonzero(np.isfinite(r['y'])):
                    if i not in used:
                        y=int(r['y'][i]==0)
                        extra[s,m,q,t,d,y].append(x[i])
        for (s,m,q,t,d,y),examples in extra.items():
            controls=retained[s,m,q,t,d,y]
            if not controls:continue
            selection=rng.integers(len(controls),size=len(examples))
            for x,idx in zip(examples,selection):
                banks[s,m].append((ident,y,x,controls[idx]))
    dest=root/'upload';dest.mkdir(exist_ok=True);audit={}
    for s in (0,1):
        path=home/'selected-contact-lessons/upload'/f'{s}.npz'
        with np.load(path) as base:
            out={k:base[k] for k in ('x','y','table','count','center','scale')}
        class_count=np.zeros(2,int);counts_by_motion=[]
        for m in (0,1):
            ids,labels,extra,control=zip(*banks[s,m])
            x=np.stack((extra,control),axis=1);labels=np.asarray(labels,np.float32)
            ids=np.array(ids);layouts,counts=np.unique(ids,return_counts=True)
            table=np.zeros((len(layouts),counts.max()),np.int32)
            for j,ident in enumerate(layouts):table[j,:counts[j]]=np.flatnonzero(ids==ident)
            out.update({f'e{m}':x,f'y{m}':labels,f'count{m}':counts,f'table{m}':table})
            hist=np.bincount(labels.astype(int),minlength=2);class_count+=hist
            counts_by_motion.append(dict(layouts=len(layouts),classes=hist.tolist(),distinct_control_features=len(np.unique(x[:,1],axis=0))))
        offered=quality['totals'][str(s)]['added']
        kept=int(class_count.sum())
        audit[s]=dict(available=offered,retained=kept,classes=class_count.tolist(),motion=counts_by_motion,
                      qualifies=bool(kept>=.75*offered and min(class_count)>=100))
        np.savez_compressed(dest/f'{s}.npz',**out)
    (root/'match-quality.json').write_text(json.dumps(audit,indent=2)+'\n')
    if not all(v['qualifies'] for v in audit.values()):raise RuntimeError('Insufficient matched supplementary lessons')
    lock={f'{s}.npz':hashlib.sha256((dest/f'{s}.npz').read_bytes()).hexdigest() for s in (0,1)}
    Path(__file__).with_name(LOCK).write_text(json.dumps(lock,indent=2)+'\n')


def draw(rng,table,count,size):
    layout=rng.integers(len(count),size=size)
    return table[layout,rng.integers(count[layout])]


def train(root,dest):
    verify(root,LOCK);dest.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        with np.load(root/f'{s}.npz') as bank:
            x,y,center,scale=[torch.from_numpy(bank[k]).cuda() for k in ('x','y','center','scale')]
            table,count=bank['table'],bank['count']
            source=[torch.from_numpy(bank[f'e{m}']).cuda() for m in (0,1)]
            labels=[torch.from_numpy(bank[f'y{m}']).cuda() for m in (0,1)]
            lookup=[(bank[f'table{m}'],bank[f'count{m}']) for m in (0,1)]
        for j,arm in enumerate(('extra','control')):
            path=dest/f'{s}-{arm}-8000.pt'
            if path.exists():continue
            torch.manual_seed(517100+s);rng=np.random.default_rng(517201+s)
            net=PassiveReader(len(center)).cuda();net.center.copy_(center);net.scale.copy_(scale)
            optimizer=torch.optim.AdamW(net.parameters(),lr=.0003)
            for step in range(1,8001):
                regular=draw(rng,table,count,72)
                motion=rng.permutation(np.repeat([0,1],36))
                samples=[draw(rng,*lookup[m],12) for m in (0,1)]
                xb=torch.cat([x[regular,motion],*[source[m][samples[m],j] for m in (0,1)]])
                yb=torch.cat([y[regular],*[labels[m][samples[m]] for m in (0,1)]])
                loss=nn.functional.binary_cross_entropy_with_logits(net(xb),yb)
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
                if step%1000==0:
                    assert torch.isfinite(loss)
                    print('removal_step',(2*s+j)*8000+step,s,arm,float(loss.detach()),flush=True)
            save(path,net.state_dict())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','train'));p.add_argument('root',type=Path);p.add_argument('output',nargs='?',type=Path);a=p.parse_args()
    if a.mode=='prepare':prepare(a.root)
    else:train(a.root,a.output)
