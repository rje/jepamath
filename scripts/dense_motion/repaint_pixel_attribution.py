"""Audit whether the local-movie correction transfers to candidate types absent from training."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.group_consistency import correct
from dense_motion.repaint_extra_links import forest
from dense_motion.repaint_folded_transfer import load_rows,trained


@torch.inference_mode()
def one(root,p,path):
    torch.set_num_threads(1)
    out=root/'attribution'/str(p)/path.name
    if out.exists():return
    home=root.parent;src=home/'repaint-folded-teaching'
    archive=load_rows(src/str(p)/(path.stem+'.pkl.gz'))
    with np.load(path) as z:logits=z['logits'];ref=z['queries'][...,[0,3],0,0]
    with np.load(root/str(p)/path.name) as data:keys=data['keys']
    flags=np.ones((2,2,2,5),bool);query=np.zeros((*flags.shape,2),int)
    # By possible, impossible, unknown, record known, native correct, movie correct,
    # newly wrong and newly correct. A layout can contribute multiple linked candidates.
    edges=np.zeros((2,2,2,3,5),int)
    for (g,a,q,t,s,d,w),r in archive.items():
        if a or d:continue
        ix=(keys[:,:5]==[g,s,q,t,w]).all(1)
        np.testing.assert_array_equal(keys[ix,5:],r['pair'])
        old,movie=logits[[0,3]][:,ix]>0
        possible=r['prior_y']==1;impossible=r['prior_y']==0
        net,=trained(src,(1226-p,),s,'material')
        ranks=np.argsort(-net(torch.from_numpy(r['prior_x'])).numpy(),kind='stable')
        mask=forest(r['n'],r['pair'],ranks)
        for j,decision in enumerate((old,movie,np.where(possible,movie,old),np.where(impossible,movie,old),
                                      np.where(np.roll(possible,1),movie,old))):
            exact=correct(r,mask&decision)
            flags[g,s,q,j]&=exact;query[g,s,q,j]+=[exact,1]
        cap=np.full(r['n'],-1,int)
        for j,node in enumerate(r['anchor']):
            if node>=0 and (r['anchor']==node).sum()==1 and r['ov'][node,j]>.5*r['area'][j]:
                cap[node]=j
        left,right=cap[r['pair']].T
        known=mask&(left>=0)&(right>=0)
        same=r['tr'][left]==r['tr'][right]
        for j,group in enumerate((possible,impossible,~(possible|impossible))):
            take=known&group;good=old==same;new=movie==same
            edges[g,s,q,j]+=[take.sum(),(take&good).sum(),(take&new).sum(),(take&good&~new).sum(),(take&~good&new).sum()]
    np.testing.assert_array_equal(query[...,:2,0],ref)
    tmp=out.with_suffix('.tmp.npz');np.savez_compressed(tmp,flags=flags,query=query,edges=edges);tmp.replace(out)


def run(root):
    banks={};trigger=False;ok=True
    for p in (612,614):
        src=root/'evaluation'/str(p)
        paths=sorted(src.glob('*.npz'))
        assert len(paths)==len(list((root/str(p)).glob('*.npz')))
        dest=root/'attribution'/str(p);dest.mkdir(parents=True,exist_ok=True)
        with ProcessPoolExecutor(8) as pool:
            jobs=[pool.submit(one,root,p,path) for path in paths]
            for j in jobs:j.result()
        blocks={k:[] for k in ('flags','query','edges')}
        for path in paths:
            with np.load(dest/path.name) as z:
                for k in blocks:blocks[k].append(z[k])
        f,q,e=(np.stack(v) for v in blocks.values())
        sums=f.sum(0);t=q.sum(0);acc=t[...,0]/t[...,1]
        loss=sums[1,:,0,0]-sums[1,:,0,1];qloss=acc[1,:,0,0]-acc[1,:,0,1]
        active=loss>=3;qa=qloss>=.03;trigger |= bool(active.any() or qa.any())
        rec=sums[1,:,0,2]-sums[1,:,0,1];qr=acc[1,:,0,2]-acc[1,:,0,1]
        n=(e[...,1,3]>0).any(axis=(1,3)).sum(0)
        localized=bool((2*rec[active]>=loss[active]).all() and (2*qr[qa]>=qloss[qa]).all())
        retention=bool((sums[1,:,1,2]>=sums[1,:,1,1]-1).all())
        ok &= localized and retention and bool((n>=12).all())
        banks[p]=dict(complete=sums.tolist(),query=t.tolist(),edges=e.sum(0).tolist(),newly_wrong_cross_layouts=n.tolist(),
             triggered_layout=active.tolist(),triggered_query=qa.tolist(),localized=localized,prominent_retained=retention)
    (root/'attribution.json').write_text(json.dumps(dict(qualifies=bool(ok and trigger),banks=banks,
        arms=['native','movie','movie_on_possible','movie_on_impossible','reassigned_permission'],
        types=['possible','impossible','unknown'],edge_counts=['witnessed','native_correct','movie_correct','newly_wrong','newly_correct']),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path)
    run(parser.parse_args().root)
