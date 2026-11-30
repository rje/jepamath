"""Matched terminal fusion fits with and without single-informative-cue observations."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from dense_motion.binding_curves_fit import save
from dense_motion.conditional_image_model import features,head,readers,read
from dense_motion.direction_curriculum_fit import verify

ARMS=('redundant','isolated')
END=32000


def prepare(root):
    home=root.parent;dest=root/'upload';dest.mkdir(exist_ok=True)
    summary={}
    for s in (0,1):
        b=read(root/'train',s);cnt=len(b['ids']);assert cnt==len(set(b['ids']))==192 and (b['ids']//1000000==452).all()
        ix=np.isfinite(b['y']);y=b['y'][ix];x=features(b,*readers(home,s))[ix];keys=b['key'][ix]
        assert ix.mean()>.90 and np.isfinite(x).all()
        lookup=defaultdict(lambda:[[] for _ in range(3)])
        for i,((ident,g,w),val) in enumerate(zip(keys,y,strict=True)):lookup[ident,w,int(val)][g].append(i)
        eligible={k:v for k,v in sorted(lookup.items()) if all(v)}
        assert {k[0] for k in eligible}==set(b['ids']) and {k[-1] for k in eligible}=={0,1}
        count=np.array([[len(p) for p in v] for v in eligible.values()]);table=np.zeros((len(count),3,count.max()),np.int32)
        for i,pools in enumerate(eligible.values()):
            for g,pool in enumerate(pools):table[i,g,:len(pool)]=pool
        report={}
        for g in range(3):
            sel=keys[:,1]==g
            for m,a in [(True,False),(False,True)]:
                flag=sel&((x[:,0]<0)==m)&((x[:,1]<0)==a)
                report[f'{g}_m{int(m)}a{int(a)}']=[int((flag&(y==i)).sum()) for i in (0,1)]
        # Require physical examples with each intended clue carrying separation,
        # for both seeds, before paying for the contrast.
        assert report['1_m1a0'][1]>100 and report['2_m0a1'][1]>100,report
        summary[s]=dict(layouts=cnt,known=len(y),candidates=len(ix),eligible=len(eligible),available=len(lookup),conflicts=report)
        np.savez_compressed(dest/f'{s}.npz',x=x,y=y.astype(np.float32),pool=table,count=count,label=[k[-1] for k in eligible])
        shutil.copy(home/'conditional-image/results'/f'{s}-image.pt',dest/f'{s}-start.pt')
    (root/'coverage.json').write_text(json.dumps(summary,indent=2)+'\n')
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.iterdir())};assert len(hashes)==4
    Path(__file__).with_name('single-cue-lock.json').write_text(json.dumps(hashes,indent=2)+'\n')


def fit(folder,replay,out):
    verify(folder,'single-cue-lock.json');verify(replay,'conditional-image-lock.json');out.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        prev=np.load(replay/f'{s}.npz');fresh=np.load(folder/f'{s}.npz')
        x,y=[torch.from_numpy(np.concatenate([prev[k],fresh[k]])).cuda() for k in ('x','y')]
        prior={(fam,tar):np.flatnonzero((prev['family']==fam)&(prev['y']==tar)) for fam in (0,1,2) for tar in (0,1)}
        table,counts,labels=fresh['pool'],fresh['count'],fresh['label'];shift=len(prev['x'])
        cells=[np.flatnonzero(labels==i) for i in (0,1)]
        initial=torch.load(folder/f'{s}-start.pt',weights_only=True,map_location='cpu')
        for i,arm in enumerate(ARMS):
            dest=out/f'{s}-{arm}.pt'
            if dest.exists():continue
            net=head().cuda();net.load_state_dict(initial);opt=torch.optim.AdamW(net.parameters(),lr=.00015)
            rng=np.random.default_rng(452771+s)
            for step in range(1,END+1):
                old=np.concatenate([rng.choice(prior[f,y],size=16 if f==2 else 8) for f in (0,1,2) for y in (0,1)])
                cell=np.concatenate([rng.choice(p,size=32) for p in cells]);v=rng.integers(4,size=64)
                which=np.where(v<2,0,v-1) if arm=='isolated' else np.zeros(64,int)
                pick=(rng.random(64)*counts[cell,which]).astype(int)
                rows=np.concatenate((old,table[cell,which,pick]+shift))
                err=torch.nn.functional.binary_cross_entropy_with_logits(net(x[rows]).flatten(),y[rows])
                opt.zero_grad(set_to_none=True);err.backward();opt.step()
                if step%500==0:
                    assert torch.isfinite(err)
                    print('cue_step',(s*len(ARMS)+i)*END+step,s,arm,float(err.detach()),flush=True)
            save(dest,net.state_dict())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('replay',nargs='?',type=Path);p.add_argument('out',nargs='?',type=Path)
    a=p.parse_args()
    if a.out:fit(a.folder,a.replay,a.out)
    else:prepare(a.folder)
