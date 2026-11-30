"""Match training support on movement strength and the direction of neighboring joins."""
import argparse
from pathlib import Path
import numpy as np
import torch
from dense_motion.camera_exposure_fit import (BindingModel,model,table,inputs,read,verify,
        legacy_sources,sample_batch,permutation,augment,save,update_readers,END)

ARMS=('baseline','turn','weak','both')


def choose(rng,index,counts,size,arm,prior=False):
    groups=rng.integers(len(counts),size=size)
    if prior:
        variant=rng.integers(2,size=size)
    else:
        a,b=rng.integers(2,size=(2,size))
        variant=2*a*int(arm in ('turn','both'))+b*int(arm in ('weak','both'))
    return index[groups,variant,(rng.random(size)*counts[groups,variant]).astype(int)]


def device_bank(data,variants):
    ix,n=table(data,variants)
    return ix,n,torch.from_numpy(data['x']).cuda(),inputs(torch.from_numpy(data['patch']).cuda(),'full'),torch.from_numpy(data['y'].astype(np.float32)).cuda()


def train(root,chain,old_patch,old_fresh,old_replay,start,out):
    for folder,lock in [(root,'turn-nudge-lock.json'),(chain,'chain-length-lock.json'),(old_patch,'appearance-lesson-lock.json'),
                        (old_fresh,'direction-curriculum-lock.json'),(old_replay,'crowded-binding-lock.json'),(start,'turn-nudge-start-lock.json')]:
        verify(folder,lock)
    out.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        fresh=read(root,s);prior=read(chain,s)
        for bank,panel in ((fresh,439),(prior,435)):
            assert len(set(bank['ids']))==192 and np.all(bank['ids']//1000000==panel)
        index,n,xx,im,yy=device_bank(fresh,4);ri,rn,rx,rm,ry=device_bank(prior,2)
        old=read(old_patch,s);ok=np.isfinite(old['y'])
        px=inputs(torch.from_numpy(old['x'][ok]).cuda(),'full');py=torch.from_numpy(old['y'][ok].astype(np.float32)).cuda()
        legacy=legacy_sources(read(old_replay,s),read(old_fresh,s),'cuda')
        w=torch.load(start/f'{s}-mixed.pt',map_location='cuda',weights_only=True)
        for j,arm in enumerate(ARMS):
            dest=out/f'{s}-{arm}.pt'
            if dest.is_file():continue
            mot=BindingModel('raw').cuda();app=model().cuda();mot.load_state_dict(w['motion']);app.load_state_dict(w['appearance'])
            opts=[torch.optim.AdamW(net.parameters(),lr=.00015) for net in (mot,app)]
            rng=np.random.default_rng(439123+s)
            for step in range(1,END+1):
                pick=choose(rng,index,n,64,arm);replay=choose(rng,ri,rn,32,arm,prior=True)
                earlier,y=sample_batch(rng,*legacy,'both_mixed')
                flip=torch.from_numpy(rng.random((2,96))<.5).cuda()
                x=torch.cat((earlier[:16],earlier[64:80],permutation(torch.cat((rx[replay],xx[pick])),*flip)))
                my=torch.cat((y[:16],y[64:80],ry[replay],yy[pick]))
                oi=rng.integers(len(px),size=32)
                rgb=augment(torch.cat((px[oi],rm[replay],im[pick])),torch.from_numpy(rng.random((2,128))<.5).cuda())
                ay=torch.cat((py[oi],ry[replay],yy[pick]))
                lm,la=update_readers(mot,app,opts,x,my,rgb,ay)
                if step%500==0:
                    assert torch.isfinite(lm) and torch.isfinite(la)
                    print('turn_step',(s*len(ARMS)+j)*END+step,s,arm,float(lm.detach()),float(la.detach()),flush=True)
            save(dest,dict(motion=mot.state_dict(),appearance=app.state_dict()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('root','chain','old_patch','old_fresh','old_replay','start','out'):p.add_argument(key,type=Path)
    a=p.parse_args();train(a.root,a.chain,a.old_patch,a.old_fresh,a.old_replay,a.start,a.out)
