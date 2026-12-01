"""Measure the initial-graph ceiling with the new chronological pixel reader."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.repaint_extra_links import forest
from dense_motion.repaint_folded_transfer import load_rows,trained
from dense_motion.repaint_onset_ceiling import result


@torch.inference_mode()
def one(root,p,path):
    torch.set_num_threads(1)
    dest=root/'graph-ceiling'/str(p)/path.name
    if dest.exists():return
    home=root.parent;src=home/'repaint-folded-teaching'
    archive=load_rows(src/str(p)/(path.stem+'.pkl.gz'))
    with np.load(path) as z:logits=z['logits'];movie_ref=z['queries'][...,[0,3],0,:]
    with np.load(root/str(p)/path.name) as z:keys=z['keys']
    flags=np.ones((2,2,2,5),bool);queries=np.zeros((*flags.shape,3),int)
    for (g,a,q,t,s,d,w),r in archive.items():
        if a or d:continue
        ix=(keys[:,:5]==[g,s,q,t,w]).all(1)
        np.testing.assert_array_equal(keys[ix,5:],r['pair'])
        native,movie=logits[[0,3]][:,ix]>0
        net,=trained(src,(1226-p,),s,'material')
        scores=net(torch.from_numpy(r['prior_x'])).numpy()
        y=r['prior_y'];active=r['active_y']
        ranks=np.argsort(-scores,kind='stable');tier=np.where(y==1,0,np.where(y==0,2,1))
        regular=forest(r['n'],r['pair'],ranks)
        witnessed=forest(r['n'],r['pair'],np.lexsort((np.arange(len(y)),-scores,tier)))
        for j,pick in enumerate((regular&native,witnessed&native,regular&movie,witnessed&movie,
                           witnessed&np.where(np.isfinite(active),active==1,native))):
            res,_=result(r,pick);queries[g,s,q,j]+=res;flags[g,s,q,j]&=bool(res[0])
    np.testing.assert_array_equal(queries[...,[0,2],:],movie_ref)
    with np.load(home/'repaint-onset-ceiling'/str(p)/path.name) as z:
        np.testing.assert_array_equal(queries[...,[0,1,4],:],z['queries'][...,0,:])
        np.testing.assert_array_equal(flags[...,[0,1,4]],z['flags'][...,0])
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,flags=flags,queries=queries);tmp.replace(dest)


def run(root):
    banks={};passed=True
    for p in (612,614):
        paths=sorted((root/'evaluation'/str(p)).glob('*.npz'))
        dst=root/'graph-ceiling'/str(p);dst.mkdir(parents=True,exist_ok=True)
        with ProcessPoolExecutor(8) as pool:
            jobs=[pool.submit(one,root,p,path) for path in paths]
            for j in jobs:j.result()
        f=[];q=[]
        for pth in paths:
            with np.load(dst/pth.name) as z:
                f.append(z['flags']);q.append(z['queries'])
        f=np.stack(f).astype(int);n=len(f);score=f.sum(0)
        changes=f[...,3]-f[...,2];fold=changes[:,1]
        draws=np.random.default_rng([635,p]).integers(n,size=(5000,n))
        ci=np.quantile(fold[draws].sum(1),[.025,.975],axis=0)
        checks=dict(all_folded=bool((score[1,:,:,3]>=.75*n).all()),
                    tray_gain=bool((changes.sum(0)[1,:,0]>=.10*n).all()),
                    prominent_retention=bool((changes.sum(0)[1,:,1]>=-1).all()))
        passed &= all(checks.values())
        banks[p]=dict(verified=n,complete=score.tolist(),queries=np.sum(q,axis=0).tolist(),checks=checks,
                extra_vs_movie=changes.sum(0).tolist(),folded_gain_interval=ci.tolist())
    (root/'graph-ceiling.json').write_text(json.dumps(dict(qualified=passed,banks=banks,
        arms=['native','witnessed_possible_native','movie','witnessed_possible_movie','witnessed_possible_and_active']),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);run(parser.parse_args().root)
