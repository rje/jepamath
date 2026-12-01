"""Replace one learned decision at a time with witnessed teaching-bank labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.group_consistency import correct
from dense_motion.repaint_folded_transfer import load_rows, trained


@torch.inference_mode()
def diagnose(path, other):
    torch.set_num_threads(1)
    rows=load_rows(path)
    flags=np.ones((2,2,2,2,4),bool)
    conf=np.zeros((2,2,2,2,2,2,2),int)
    for s in (0,1):
        group=[(key,r) for key,r in rows.items() if key[4]==s]
        cuts=np.cumsum([len(r['pair']) for _,r in group])[:-1]
        decisions=[]
        for head,key in (('material','prior_x'),('movement','x')):
            x=torch.from_numpy(np.concatenate([r[key] for _,r in group]))
            net,=trained(path.parent.parent,(other,),s,head)
            decisions.append(np.split(net(x).numpy()>0,cuts))
        for ((g,a,q,_,_,_,_),r),possible,active in zip(group,*decisions,strict=True):
            p,m=[r[k] for k in ('prior_y','active_y')]
            pstar=np.where(np.isfinite(p),p==1,possible)
            mstar=np.where(np.isfinite(m),m==1,active)
            for i,(target,pred) in enumerate(((p,possible),(m,active))):
                known=np.isfinite(target)
                code=2*target[known].astype(int)+pred[known]
                conf[g,a,s,q,i]+=np.bincount(code,minlength=4).reshape(2,2)
            for j,edge in enumerate((possible&active,pstar&active,possible&mstar,pstar&mstar)):
                flags[g,a,s,q,j]&=correct(r,edge)
    return flags,conf


def study(root):
    assert not json.loads((root/'training.json').read_text())['qualifies']
    results={}
    criteria=np.ones(3,bool)
    for p,other in ((612,614),(614,612)):
        paths=sorted((root/str(p)).glob('*.pkl.gz'))
        with ProcessPoolExecutor(8) as pool:
            tasks=[pool.submit(diagnose,path,other) for path in paths]
            f,conf=map(np.stack,zip(*(t.result() for t in tasks)))
        with np.load(root/f'transfer-{p}.npz') as baseline:
            np.testing.assert_array_equal(f[...,0],baseline['flags'][...,4])
        original=f[:,1,0,:,1,0]
        supplied=f[:,1,0,:,1,1:]
        gains=(~original[...,None]&supplied).sum(0)
        losses=(original[...,None]&~supplied).sum(0)
        missed=(~original).sum(0)[:,None]
        criteria&=((gains>=3)&(4*gains>=missed)).all(0)
        results[p]=dict(complete=f.sum(0).tolist(),confusion=conf.sum(0).tolist(),
                        folded_rescued=gains.tolist(),folded_lost=losses.tolist())
    (root/'attribution.json').write_text(json.dumps(dict(banks=results,
        arms=['trained','supplied_possible','supplied_activity_on_possible','both'],
        intervention_priorities=criteria.tolist(),
        confusion_axes=['shape','amplitude','seed','paint','possible_or_activity','witness','prediction']),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    study(p.parse_args().root)
