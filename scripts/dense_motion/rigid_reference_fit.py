"""Equal-duration ordinary and rigid-reference motion fits on the same observed departures."""
import argparse
from pathlib import Path
import numpy as np
import torch
from dense_motion.turn_nudge_fit import choose,table,verify,read,legacy_sources,sample_batch,permutation,save,END
from dense_motion.rigid_reference_model import BindingModel,CenteredMotion

ARMS=('ordinary','centered')


def network(arm,initial):
    if arm=='ordinary':
        net=BindingModel('raw');net.load_state_dict(initial)
    else:
        net=CenteredMotion();net.reader.load_state_dict(initial)
    return net


def pool(root,s,variants,expected):
    b=read(root,s)
    assert len(set(b['ids']))==192 and np.all(b['ids']//1000000==expected)
    index,counts=table(b,variants)
    return index,counts,torch.from_numpy(b['x']).cuda(),torch.from_numpy(b['y'].astype(np.float32)).cuda()


def train(fresh,replay,earlier,old,start,out):
    for folder,name in [(fresh,'turn-nudge'),(replay,'chain-length'),(earlier,'direction-curriculum'),
                        (old,'crowded-binding'),(start,'rigid-reference-start')]:
        verify(folder,name+'-lock.json')
    out.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        ix,n,x,y=pool(fresh,s,4,439);rx,rn,xx,yy=pool(replay,s,2,435)
        legacy=legacy_sources(read(old,s),read(earlier,s),'cuda')
        initial=torch.load(start/f'{s}-both.pt',map_location='cpu',weights_only=True)['motion']
        for j,arm in enumerate(ARMS):
            dest=out/f'{s}-{arm}.pt'
            if dest.is_file():continue
            net=network(arm,initial).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.00015)
            rng=np.random.default_rng(443891+s)
            for step in range(1,END+1):
                cur=choose(rng,ix,n,64,'both');prev=choose(rng,rx,rn,32,'both',prior=True)
                prior,labels=sample_batch(rng,*legacy,'both_mixed')
                flips=torch.from_numpy(rng.random((2,96))<.5).cuda()
                batch=torch.cat((prior[:16],prior[64:80],permutation(torch.cat((xx[prev],x[cur])),*flips)))
                target=torch.cat((labels[:16],labels[64:80],yy[prev],y[cur]))
                loss=torch.nn.functional.binary_cross_entropy_with_logits(net(batch).flatten(),target)
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%500==0:
                    assert torch.isfinite(loss)
                    print('rigid_step',(s*len(ARMS)+j)*END+step,s,arm,float(loss.detach()),flush=True)
            save(dest,net.state_dict())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('fresh','replay','earlier','old','start','out'):p.add_argument(k,type=Path)
    a=p.parse_args();train(a.fresh,a.replay,a.earlier,a.old,a.start,a.out)
