"""Choose contact lessons by frozen model uncertainty with a query- and class-matched control."""
import json
import numpy as np
import torch
from torch import nn

from dense_motion.passive_contact_fit import PassiveReader, save


@torch.inference_mode()
def selection(root,s,bank):
    from dense_motion.passive_contact_score import load_reader
    net=load_reader(root.parent/'directional-lesson-517/results'/f'{s}-mixed_vector-8000.pt')
    rng=np.random.default_rng(521401+s)
    sampled=[]
    totals=np.zeros((2,2,3),int)  # subset, motion, observations / correct forecasts / valid targets
    overlap=0
    for _,x,y,lift in bank:
        logits=net(torch.from_numpy(x.reshape(-1,x.shape[-1]))).numpy().reshape(-1,2)
        k=min(2,len(y))
        target=np.argsort(abs(logits).mean(1),kind='stable')[:k]
        control=np.concatenate([rng.choice(np.flatnonzero(y==c),int((y[target]==c).sum()),replace=False) for c in (0,1)])
        assert len(target)==len(control)==k
        np.testing.assert_array_equal(np.sort(y[target]),np.sort(y[control]))
        mask=np.zeros((len(x),2),bool)
        for i,indices in enumerate((target,control)):
            mask[indices,i]=True
            totals[i,:,0]+=k
            totals[i,:,1]+=((logits[indices]>0)==y[indices,None]).sum(0)
            totals[i,:,2]+=(y[indices,None]==lift[indices]).sum(0)
        overlap+=int(mask.all(1).sum())
        sampled.append(mask)
    agreement=totals[:,:,2]/totals[:,:,0]
    error=1-totals[:,:,1]/totals[:,:,0]
    qualifies=bool(agreement.min()>=.95 and error[0].mean()>error[1].mean())
    return np.concatenate(sampled),dict(rows=int(totals[0,0,0]),overlap=overlap,agreement=agreement.tolist(),
                                        original_error=error.tolist(),qualifies=qualifies)


def train_secondary(root,out):
    if not all(v['qualifies'] for v in json.loads((root/'curriculum.json').read_text()).values()):
        return
    for s in (0,1):
        with np.load(root/f'{s}.npz') as z:
            x=torch.from_numpy(z['x']).cuda()
            y=torch.from_numpy(z['y']).cuda()
            counts=z['count']
            table=z['table']
            center,scale=[torch.from_numpy(z[k]).cuda() for k in ('center','scale')]
            masks=z['subsets']
        for j,name in enumerate(('uncertain','matched')):
            path=out/f'{s}-{name}-8000.pt'
            if path.exists():
                continue
            eligible=[ids[:n][masks[ids[:n],j]] for ids,n in zip(table,counts)]
            lengths=np.array([len(v) for v in eligible])
            assert lengths.min()>0
            choices=np.zeros((len(lengths),max(lengths)),int)
            for ix,ids in enumerate(eligible):
                choices[ix,:len(ids)]=ids
            torch.manual_seed(517100+s)
            rng=np.random.default_rng(517201+s)
            model=PassiveReader(len(center)).cuda()
            model.center.copy_(center)
            model.scale.copy_(scale)
            optimizer=torch.optim.AdamW(model.parameters(),lr=.0003)
            for step in range(1,8001):
                full,sub=rng.integers(len(counts),size=(2,48))
                indices=np.r_[table[full,rng.integers(counts[full])],choices[sub,rng.integers(lengths[sub])]]
                motion=rng.permutation(np.repeat([0,1],48))
                loss=nn.functional.binary_cross_entropy_with_logits(model(x[indices,motion]),y[indices])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if step%1000==0:
                    assert torch.isfinite(loss)
                    print('directional_step',16000+(2*s+j)*8000+step,s,name,float(loss.detach()),flush=True)
            save(path,model.state_dict())
