"""Compare matched paint exposure on close versus separated pairs under motion supervision."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from dense_motion.binding_curves_fit import save
from dense_motion.direction_curriculum_fit import verify
from dense_motion.model import DenseMotion,loss

ARMS=('familiar','separate','crossed')
STEPS=6000


def qualify(root):
    dest=root/'upload';coverage={}
    for c in range(4):
        b=np.load(dest/f'{c}.npz');ids=b['ids'];assert len(set(ids))==48 and (ids//1000000==449).all()
        assert b['im'].shape==(48,2,3,128,128,3) and b['label'].shape==(48,2,3,128,128)
        expected=np.broadcast_to([2,2,1],(48,2,3))
        assert np.array_equal(b['label'].max((-2,-1)),expected)
        assert not np.any((b['label']>0)&~b['keep'])
        audit=json.loads((root/f'cell-{c}.json').read_text())
        assert audit['min_motion_iou']>=.98
        coverage[c]=dict(layouts=48,rejections=audit['rejected'],min_motion_iou=audit['min_motion_iou'])
    for s in (0,1):shutil.copy(root.parent/'near-pair-fit/results'/f'near-{s}.pt',dest/f'start-{s}.pt')
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.iterdir())}
    assert len(hashes)==6
    Path(__file__).with_name('close-pair-paint-lock.json').write_text(json.dumps(hashes,indent=2)+'\n')
    (root/'coverage.json').write_text(json.dumps(coverage,indent=2)+'\n')


def fit(new,prior,out):
    verify(new,'close-pair-paint-lock.json');verify(prior,'near-pair-lock.json')
    out.mkdir(exist_ok=True,parents=True)
    keys=('im','label','keep')
    old={k:[] for k in keys};fresh={k:[] for k in keys}
    for c in range(4):
        b=np.load(prior/f'{c}.npz');z=np.load(new/f'{c}.npz')
        for k in keys:
            old[k].append(b[k][b['old']]);fresh[k].append(z[k])
    old={k:torch.from_numpy(np.concatenate(v)).cuda() for k,v in old.items()}
    fresh={k:torch.from_numpy(np.concatenate(v)).cuda() for k,v in fresh.items()}
    assert len(fresh['im'])==192
    for s in (0,1):
        init=torch.load(new/f'start-{s}.pt',weights_only=True,map_location='cpu')
        for i,arm in enumerate(ARMS):
            if (out/f'{s}-{arm}-{STEPS}.pt').exists():continue
            net=DenseMotion().cuda().to(memory_format=torch.channels_last);net.load_state_dict(init)
            opt=torch.optim.AdamW(net.parameters(),lr=.0003);rng=np.random.default_rng(449331+s)
            geom=np.array([0]*4+[1]*4+[2]*2)
            for step in range(1,STEPS+1):
                ix=rng.integers(len(old['im']),size=6);layout=rng.integers(192,size=10)
                paint=np.zeros(10,int)
                if arm=='crossed':paint[:4]=1
                if arm=='separate':paint[4:8]=1
                # All arms receive the same familiar rigid controls. Draws differ
                # only in which paired paint version enters the two pair groups.
                im,y,keep=[torch.cat((old[k][ix],fresh[k][layout,paint,geom])) for k in keys]
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):logits=net(im)
                err=loss(logits,y,keep);err.backward();opt.step()
                if step%100==0:
                    assert torch.isfinite(err)
                    print('paint_step',(s*len(ARMS)+i)*STEPS+step,s,arm,float(err.detach()),flush=True)
                if step in (1500,STEPS):save(out/f'{s}-{arm}-{step}.pt',net.state_dict())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('new',type=Path);p.add_argument('prior',type=Path,nargs='?');p.add_argument('out',type=Path,nargs='?')
    a=p.parse_args()
    if a.out:fit(a.new,a.prior,a.out)
    else:qualify(a.new)
