"""Matched extra experience in one versus two real views of the same physical layouts."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from dense_motion.direction_curriculum_fit import verify,sample_batch,permutation
from dense_motion.assembly_lesson_fit import legacy_sources
from dense_motion.crowded_binding_fit import read
from dense_motion.binding_curves_fit import BindingModel,save
from dense_motion.appearance_lesson_fit import model,inputs,augment

ARMS=('reference','mixed')
END=32000


def table(bank,variants=2):
    by=defaultdict(lambda:[[] for _ in range(variants)])
    for j,(row,y) in enumerate(zip(bank['key'],bank['y'],strict=True)):
        if np.isfinite(y):
            ident,i,q,t,m,w,a,b=row
            by[ident,w,int(y)][i].append(j)
    eligible=[v for k,v in sorted(by.items()) if all(len(view)>0 for view in v)]
    count=np.array([[len(view) for view in g] for g in eligible])
    indices=np.zeros((len(count),variants,count.max()),dtype=np.int64)
    for j,pool in enumerate(eligible):
        for i,view in enumerate(pool):indices[j,i,:len(view)]=view
    return indices,count


def select(rng,index,n,arm):
    cell=rng.integers(len(n),size=64);view=rng.integers(2,size=64)
    if arm=='reference':view.fill(0)
    return index[cell,view,(rng.random(64)*n[cell,view]).astype(int)]


def update_readers(mot,app,opts,x,my,rgb,ay):
    motion_loss=torch.nn.functional.binary_cross_entropy_with_logits(mot(x).flatten(),my)
    appearance_loss=torch.nn.functional.binary_cross_entropy_with_logits(app(rgb).flatten(),ay)
    for opt,loss in zip(opts,(motion_loss,appearance_loss),strict=True):
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return motion_loss,appearance_loss


def train(root,old_patch,old_fresh,old_replay,start,out,*,lesson='camera-exposure',panel=429):
    # Both controlled comparisons share this sampler. Axis 1 denotes camera
    # for the camera study and number of visible parts for the chain study.
    for folder,name in [(root,f'{lesson}-lock.json'),(old_patch,'appearance-lesson-lock.json'),
                        (old_fresh,'direction-curriculum-lock.json'),(old_replay,'crowded-binding-lock.json'),
                        (start,f'{lesson}-start-lock.json')]:verify(folder,name)
    out.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        data=read(root,s);assert len(set(data['ids']))==len(data['ids'])==192 and np.all(data['ids']//1000000==panel)
        prior=read(old_patch,s);ok=np.isfinite(prior['y'])
        px=inputs(torch.from_numpy(prior['x'][ok]).cuda(),'full')
        py=torch.from_numpy(prior['y'][ok].astype(np.float32)).cuda()
        legacy=legacy_sources(read(old_replay,s),read(old_fresh,s),'cuda')
        xx=torch.from_numpy(data['x']).cuda();im=inputs(torch.from_numpy(data['patch']).cuda(),'full')
        yy=torch.from_numpy(data['y'].astype(np.float32)).cuda();index,n=table(data)
        for j,arm in enumerate(ARMS):
            dest=out/f'{s}-{arm}.pt'
            if dest.is_file():continue
            mot=BindingModel('raw').cuda();app=model().cuda()
            mot.load_state_dict(torch.load(start/f'{s}-motion.pt',map_location='cuda',weights_only=True))
            app.load_state_dict(torch.load(start/f'{s}-appearance.pt',map_location='cuda',weights_only=True))
            opts=[torch.optim.AdamW(net.parameters(),lr=.00015) for net in (mot,app)]
            rng=np.random.default_rng(panel*1000+123+s)
            for step in range(1,END+1):
                ix=select(rng,index,n,arm)
                old,y=sample_batch(rng,*legacy,'both_mixed')
                flips=torch.from_numpy(rng.random((2,64))<.5).cuda()
                x=torch.cat((old[:32],old[64:96],permutation(xx[ix],*flips)))
                my=torch.cat((y[:32],y[64:96],yy[ix]))
                old_ix=rng.integers(len(px),size=64)
                flip=torch.from_numpy(rng.random((2,128))<.5).cuda()
                rgb=augment(torch.cat((px[old_ix],im[ix])),flip);ay=torch.cat((py[old_ix],yy[ix]))
                lm,la=update_readers(mot,app,opts,x,my,rgb,ay)
                if step%500==0:
                    assert torch.isfinite(lm) and torch.isfinite(la)
                    print('camera_step',(s*len(ARMS)+j)*END+step,s,arm,float(lm.detach()),float(la.detach()),flush=True)
            save(dest,dict(motion=mot.state_dict(),appearance=app.state_dict()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('root','old_patch','old_fresh','old_replay','start','out'):p.add_argument(name,type=Path)
    p.add_argument('--chain-length',action='store_true')
    a=p.parse_args();kwargs=dict(lesson='chain-length',panel=435) if a.chain_length else {}
    train(a.root,a.old_patch,a.old_fresh,a.old_replay,a.start,a.out,**kwargs)
