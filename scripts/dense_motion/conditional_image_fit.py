"""Fit the matched confidence, image-informed, and chain-only fusion heads."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from dense_motion.binding_curves_fit import save
from dense_motion.conditional_image_model import ARMS,features,head,head_inputs,read,readers
from dense_motion.direction_curriculum_fit import verify

END=32000


def prepare(root):
    home=root.parent
    payload=root/'upload';payload.mkdir(exist_ok=True)
    audit={}
    for s in (0,1):
        mot,app=readers(home,s)
        xs=[];ys=[];families=[]
        for j,(folder,panel,count) in enumerate([(home/'chain-length/upload',435,192),(home/'turn-nudge/upload',439,192),(root/'train/held',445,96)]):
            b=read(folder,s);assert len(set(b['ids']))==count and (b['ids']//1000000==panel).all()
            valid=np.isfinite(b['y']);target=b['y'][valid].astype(np.float32)
            x=features(b,mot,app)[valid]
            assert valid.mean()>=.9 and np.isfinite(x).all() and set(target)=={0.,1.}
            xs.append(x);ys.append(target);families.append(np.full(len(x),j))
            audit[f'{s}_{panel}']=dict(layouts=count,candidates=len(valid),known=int(valid.sum()),bound=int((target==0).sum()),split=int((target==1).sum()))
        np.savez_compressed(payload/f'{s}.npz',x=np.concatenate(xs),y=np.concatenate(ys),family=np.concatenate(families))
    (root/'coverage.json').write_text(json.dumps(audit,indent=2)+'\n')
    lock={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(payload.glob('*.npz'))}
    Path(__file__).with_name('conditional-image-lock.json').write_text(json.dumps(lock,indent=2)+'\n')


def fit(folder,out):
    verify(folder,'conditional-image-lock.json');out.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        b=np.load(folder/f'{s}.npz');xx=torch.from_numpy(b['x']).cuda();yy=torch.from_numpy(b['y']).cuda()
        pools={(fam,y):np.flatnonzero((b['family']==fam)&(b['y']==y)) for fam in (0,1,2) for y in (0,1)}
        assert all(len(v)>0 for v in pools.values())
        for i,arm in enumerate(ARMS):
            dest=out/f'{s}-{arm}.pt'
            if dest.is_file():continue
            torch.manual_seed(445331+s);net=head().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0003)
            rng=np.random.default_rng(445151+s);x=head_inputs(xx,arm)
            for step in range(1,END+1):
                rows=[]
                for y in (0,1):
                    for family in (0,1):
                        rows.extend(rng.choice(pools[family,y],16))
                    if arm=='chain_only':
                        for family in (0,1):rows.extend(rng.choice(pools[family,y],16))
                    else:rows.extend(rng.choice(pools[2,y],32))
                logits=net(x[rows]).flatten()
                loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,yy[rows])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%500==0:
                    assert torch.isfinite(loss)
                    print('fusion_step',(s*len(ARMS)+i)*END+step,s,arm,float(loss.detach()),flush=True)
            save(dest,net.state_dict())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('out',nargs='?',type=Path)
    a=p.parse_args()
    if a.out is None:prepare(a.folder)
    else:fit(a.folder,a.out)
