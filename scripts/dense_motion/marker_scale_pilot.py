"""Measure the effect of a fixed image pyramid on small-cap expressibility."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from dense_motion.passive_contact_data import collect,read
from dense_motion.learn_directional_motion import frozen_readers,features
from dense_motion.passive_contact_score import evaluate
from dense_motion.passive_proposal_ceiling import outcome
from dense_motion.sideways_contact_transfer import render


@torch.inference_mode()
def multiscale(net,frames):
    out=[]
    for images in frames.split(16):
        base=net(images).sigmoid()
        big=F.interpolate(images.permute(0,3,1,2).float(),size=(176,176),mode='bilinear',align_corners=False)
        pr=net(big.permute(0,2,3,1)).sigmoid()
        smaller=F.interpolate(pr,size=base.shape[-2:],mode='bilinear',align_corners=False)
        out.append(((base+smaller)*.5)[:,0])
    return torch.cat(out).numpy()


def assess(root):
    lesson=root.parent/'directional-lesson-517';source=root.parent/'passive-directions-517-lateral'
    nets=frozen_readers(lesson,lesson/'results')
    scores,raw,known,failed,iv=evaluate(root,nets,['mixed_vector'],517,root,input_features=features)
    with np.load(root/'layouts.npz') as z:ids=z['ids']
    with np.load(lesson/'lateral-limits.npz') as z:
        np.testing.assert_array_equal(ids,z['ids']);orig=z['possible']
    with np.load(lesson/'lateral/layouts.npz') as z:
        np.testing.assert_array_equal(ids,z['ids']);old={k:z[k][:,0] for k in raw}
    limits=[]
    for ident in ids:
        file=root/f'{ident}.pkl.gz';ok=np.ones((2,2),bool)
        if file.exists():
            a=read(file);b=read(source/file.name)
            assert a['starts']==b['starts'] and a['rows'].keys()==b['rows'].keys()
            for k,row in a['rows'].items():
                s,q=k[:2];np.testing.assert_array_equal(row['tr'],b['rows'][k]['tr'])
                if ok[s,q]:ok[s,q]=(row['tr']>=0).all() and outcome(row)=='possible'
        else:ok[:]=False
        limits.append(ok)
    limits=np.stack(limits);cell,rem=np.divmod(ids-517000000,200000);size=(rem//2000+cell)%2
    table={};changes={}
    for s,q in np.ndindex(2,2):
        k=f'{s}_{q}_mixed_vector';pred=np.array(raw[k])[:,0]
        for j,idx in [('small',size==0),('large',size==1),('all',size>=0)]:
            table[f'{s}_{q}_{j}']=[int(v[idx].sum()) for v in (orig[:,s,q],limits[:,s,q],old[k],pred)]
        changes[f'{s}_{q}']=[iv(limits[:,s,q].astype(float)-orig[:,s,q]),iv(pred-old[k])]
        assert (pred<=limits[:,s,q]).all()
    diff=lambda key,b,a:table[key][a]-table[key][b]
    gate=sum(known)>=61 and diff('0_1_small',0,1)>=4 and diff('0_1_large',0,1)>=-1 and diff('1_1_all',0,1)>=-1 and all(diff(f'{s}_1_all',2,3)>=-1 for s in (0,1))
    (root/'final.json').write_text(json.dumps(dict(verified=sum(known),replicate=bool(gate),table=table,paired=changes,scores=scores),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--fold',type=int);a=p.parse_args();a.root.mkdir(exist_ok=True)
    if a.cell is None:assess(a.root)
    else:collect(a.root,517,a.cell,a.fold,renderer=render,include_direction=True,marker_readout=multiscale)
