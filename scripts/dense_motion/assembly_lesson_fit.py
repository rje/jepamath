"""Match the added assembly lesson with shuffled targets and legacy-only continuation."""
import argparse
from pathlib import Path
import numpy as np
import torch
from dense_motion.binding_curves_fit import BindingModel,save
from dense_motion.direction_curriculum_fit import read,verify,draw_table,sample_batch,permutation

LESSONS=('legacy','shuffled','observed')


def legacy_sources(old,fresh,device):
    valid=np.isfinite(old['y'])
    table,counts=draw_table(fresh)
    xx=[torch.from_numpy(x).to(device) for x in (old['x'][valid],fresh['x'])]
    yy=[torch.from_numpy(x.astype(np.float32)).to(device) for x in (old['y'][valid],fresh['y'])]
    return table,counts,xx,yy


def assembly_sources(bank,s,device):
    valid=np.isfinite(bank['y'])
    ids=bank['key'][valid,0]
    true=bank['y'][valid].astype(np.float32)
    shuffled=true.copy()
    rng=np.random.default_rng(421891+s)
    for ident in np.unique(ids):
        mask=ids==ident
        shuffled[mask]=rng.permutation(true[mask])
    return [torch.from_numpy(x).to(device) for x in (bank['x'][valid],true,shuffled)]


def batch(rng,legacy,assembly,arm):
    hist,y=sample_batch(rng,*legacy,'both_mixed')
    # Rows 0:64 and 64:128 are the two legacy populations in sample_batch.
    common=torch.cat((hist[:32],hist[64:96]))
    common_y=torch.cat((y[:32],y[64:96]))
    x,true,shuffled=assembly
    ix=rng.integers(len(x),size=64)
    a,b=torch.from_numpy(rng.random((2,64))<.5).to(x.device)
    if arm=='legacy':
        extra=torch.cat((hist[32:64],hist[96:]))
        target=torch.cat((y[32:64],y[96:]))
    else:
        extra=permutation(x[ix],a,b)
        target=(true if arm=='observed' else shuffled)[ix]
    return torch.cat((common,extra)),torch.cat((common_y,target))


def train(new_root,fresh_root,old_root,start_root,out):
    verify(new_root,'assembly-lesson-lock.json')
    verify(start_root,'assembly-lesson-start-lock.json')
    verify(fresh_root,'direction-curriculum-lock.json')
    verify(old_root,'crowded-binding-lock.json')
    out.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        old=read(old_root,s);fresh=read(fresh_root,s);new=read(new_root,s)
        for bank,base,count in [(old,409,96),(fresh,413,96),(new,421,192)]:
            assert len(set(bank['ids']))==len(bank['ids'])==count and np.all(bank['ids']//1000000==base)
        legacy=legacy_sources(old,fresh,'cuda')
        assembly=assembly_sources(new,s,'cuda')
        for j,arm in enumerate(LESSONS):
            finished=out/f'{s}-{arm}.pt'
            if finished.exists():continue
            rng=np.random.default_rng(421941+s)
            net=BindingModel('raw').cuda()
            net.load_state_dict(torch.load(start_root/f'{s}-raw-100000.pt',map_location='cuda',weights_only=True))
            opt=torch.optim.AdamW(net.parameters(),lr=.0003)
            for step in range(1,32001):
                x,y=batch(rng,legacy,assembly,arm)
                loss=torch.nn.functional.binary_cross_entropy_with_logits(net(x).flatten(),y)
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%1000==0:
                    assert torch.isfinite(loss)
                    print('assembly_step',(s*3+j)*32000+step,s,arm,float(loss.detach()),flush=True)
            save(finished,net.state_dict())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('new','fresh','old','start','out'):p.add_argument(name,type=Path)
    a=p.parse_args();train(a.new,a.fresh,a.old,a.start,a.out)
