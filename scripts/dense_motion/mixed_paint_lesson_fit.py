"""Control the pigment exposures and physical targets while changing within-object paint diversity."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import torch
from dense_motion.appearance_lesson_fit import augment, inputs, model, read, save, verify

ARMS=('uniform','mixed')
END=8000


def prepare(root):
    dest=root/'upload';dest.mkdir(exist_ok=True)
    proof={}
    for s in (0,1):
        b=read(root/'train',s);ids=b['ids'];keys=b['key']
        assert len(set(ids))==len(ids)==192 and np.all(ids//1000000==460)
        assert len(np.unique(keys,axis=0))==len(keys)
        pools=[np.flatnonzero(keys[:,0]==i) for i in ids]
        count=np.array([len(k) for k in pools]);assert count.min()>0
        table=np.zeros((len(ids),count.max()),np.int32)
        for i,p in enumerate(pools):table[i,:len(p)]=p
        audits=[json.loads((root/'train'/f'audit-{c}.json').read_text())['counts'][s] for c in range(4)]
        totals={k:sum(a.get(k,0) for a in audits) for k in ('candidates','joined','separate','unreadable','disagree')}
        assert totals['joined']+totals['separate']==len(keys) and len(keys)>.90*totals['candidates']
        assert min(totals['joined'],totals['separate'])>1000
        changed=(b['pictures'][:,0,:3]!=b['pictures'][:,1,:3]).any((1,2,3))
        assert changed.mean()>.95
        previous=root.parent/'painted-appearance'
        with np.load(previous/'upload'/f'{s}.npz') as replay:
            np.savez_compressed(dest/f'{s}.npz',pictures=b['pictures'],y=b['y'].astype(np.float32),table=table,count=count,
                                replay=replay['replay'],prior_y=replay['prior_y'])
        shutil.copy(previous/'results'/f'{s}-varied-8000.pt',dest/f'{s}-start.pt')
        proof[s]=dict(layouts=len(ids),rows=len(keys),changed=int(changed.sum()),**totals)
    (root/'coverage.json').write_text(json.dumps(proof,indent=2)+'\n')
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.iterdir())}
    assert len(hashes)==4
    Path(__file__).with_name('mixed-paint-lesson-lock.json').write_text(json.dumps(hashes,indent=2)+'\n')


def train(folder,out):
    verify(folder,'mixed-paint-lesson-lock.json');out.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        b=np.load(folder/f'{s}.npz');pictures=torch.from_numpy(b['pictures']).cuda()
        views=inputs(pictures.flatten(0,1),'full').reshape(*pictures.shape)
        replay=inputs(torch.from_numpy(b['replay']).cuda(),'full')
        y,prior=[torch.from_numpy(b[k]).cuda() for k in ('y','prior_y')]
        table,count=b['table'],b['count']
        for i,arm in enumerate(ARMS):
            if (out/f'{s}-{arm}-{END}.pt').exists():continue
            net=model().cuda();net.load_state_dict(torch.load(folder/f'{s}-start.pt',weights_only=True,map_location='cpu'))
            opt=torch.optim.AdamW(net.parameters(),lr=.00015);rng=np.random.default_rng(460932+s)
            for step in range(1,END+1):
                group=rng.integers(len(count),size=64);ix=table[group,(rng.random(64)*count[group]).astype(int)]
                replay_ix=rng.integers(len(prior),size=32)
                orient=rng.permutation(64)%2
                mixed=rng.permutation(64)%2
                pic=orient+2*mixed*i
                x=torch.cat((views[ix,pic],replay[replay_ix]));target=torch.cat((y[ix],prior[replay_ix]))
                flip=torch.from_numpy(rng.random((2,96))<.5).cuda()
                loss=torch.nn.functional.binary_cross_entropy_with_logits(net(augment(x,flip)).flatten(),target)
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%500==0:
                    assert torch.isfinite(loss)
                    print('paint_mix_step',(2*s+i)*END+step,s,arm,float(loss.detach()),flush=True)
                if step in (2000,END):save(out/f'{s}-{arm}-{step}.pt',net.state_dict())


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',nargs='?',type=Path);a=p.parse_args()
    if a.out:train(a.root,a.out)
    else:prepare(a.root)
