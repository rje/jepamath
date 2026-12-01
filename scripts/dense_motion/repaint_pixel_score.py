"""Evaluate learned single-movie movement corrections on the opposite layout bank."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.motion_evidence_held import window
from dense_motion.repaint_extra_links import forest
from dense_motion.repaint_folded_predict import observe,final_to_initial
from dense_motion.repaint_folded_transfer import load_rows,trained
from dense_motion.repaint_onset_ceiling import result
from dense_motion.repaint_pixel_fit import ARMS,SCALE_ARMS,fitted,predictions
from dense_motion.sideways_contact_transfer import render,settings,coatings


@torch.inference_mode()
def one(root,p,path,arms=ARMS):
    torch.set_num_threads(1)
    out=root/'evaluation'/str(p)/path.name
    if out.exists():return
    home=root.parent;source=home/'repaint-folded-teaching';ident=int(path.stem)
    rows=load_rows(source/str(p)/f'{ident}.pkl.gz');c,k=divmod((ident-p*1000000)//1000,200)
    with np.load(path) as z:
        keys=z['keys'];raw=z['raw'];native=z['motion'];visible=z['visible']
    num=1+len(arms)
    probs=np.tile(native,(num,1))
    for s in (0,1):
        pick=keys[:,1]==s
        for a,arm in enumerate(arms):
            probs[a+1,pick]=predictions(fitted(root,1226-p,s,arm),raw[pick],native[pick],visible[pick])
    flags=np.ones((2,2,2,num,2),bool);queries=np.zeros((*flags.shape,3),int)
    labels=np.zeros((2,2,2,num,4),int)
    counting=np.zeros((2,2,2,num,2,4),int)
    for g,q,t in np.ndindex(2,2,2):
        f=render(ident,c,k,4,settings(101+c,k,4,False),coatings(ident,c,k,False)[q],sign=t,
                 strength=.48,early_rotation=True,chain_arrangement=('open','folded')[g],fold_clearance=True)
        counts=np.full((2,8,num,2),-1,int)
        exact=np.zeros_like(counts,bool)
        for s,w in np.ndindex(2,8):
            r=rows[g,0,q,t,s,0,w];end=rows[g,0,q,t,s,1,w]
            select=(keys[:,:5]==[g,s,q,t,w]).all(1)
            np.testing.assert_array_equal(keys[select,5:],r['pair'])
            scores=probs[:,select]
            np.testing.assert_array_equal(scores[0]>0,r['frozen_join'])
            net,=trained(source,(1226-p,),s,'material')
            def graph(v):
                logit=net(torch.from_numpy(v['prior_x'])).numpy()
                return forest(v['n'],v['pair'],np.argsort(-logit,kind='stable'))
            possible=graph(r);active=r['active_y']
            centers,_,_=observe(home,f['movies'][w],f['empty'],window(f),s)
            tracks=final_to_initial(centers)
            fallback=result(end,graph(end)&end['frozen_join']) if tracks is None else None
            for a,pick in enumerate(scores>0):
                labels[g,s,q,a]+=[(active==0).sum(),((active==0)&~pick).sum(),(active==1).sum(),((active==1)&pick).sum()]
                initial,group=result(r,possible&pick)
                if tracks is None:
                    last,terminal=fallback
                else:
                    terminal=group[tracks];pairs=np.transpose(np.triu_indices(end['n'],1))
                    last=result(dict(end,pair=pairs),terminal[pairs[:,0]]==terminal[pairs[:,1]])[0]
                for d,m in enumerate((initial,last)):
                    flags[g,s,q,a,d]&=bool(m[0])
                    queries[g,s,q,a,d]+=m
                    counts[s,w,a,d]=len(set(group if d==0 else terminal))
                    exact[s,w,a,d]=bool(m[0])
        physical=[rows[g,0,q,t,0,0,w]['tr'] for w in range(8)]
        state=[np.diff(v)!=0 for v in physical]
        pairs=[(a,b) for a in range(8) for b in range(8) if
               np.sum(state[a]!=state[b])==1 and state[b].sum()==state[a].sum()+1]
        assert len(pairs)==12 and (counts>=0).all()
        for joined,split in pairs:
            left=counts[:,joined];right=counts[:,split]
            counting[g,:,q,:,:,0]+=(right-left)==1
            counting[g,:,q,:,:,1]+=(left==len(set(physical[joined])))&(right==len(set(physical[split])))
            counting[g,:,q,:,:,2]+=exact[:,joined]&exact[:,split]
            counting[g,:,q,:,:,3]+=1
    with np.load(home/'repaint-onset-ceiling'/str(p)/path.name) as z:
        np.testing.assert_array_equal(flags[...,0,:],z['flags'][...,0,:])
        np.testing.assert_array_equal(queries[...,0,:,:],z['queries'][...,0,:,:])
    tmp=out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,flags=flags,queries=queries,labels=labels,counting=counting,logits=probs)
    tmp.replace(out)


def run(root,scaled=False):
    arms=SCALE_ARMS if scaled else ARMS
    original=root.parent/'repaint-forecast-pixels' if scaled else root
    banks={};passed=True;movie=1+arms.index('movie')
    for p in (612,614):
        dst=root/'evaluation'/str(p);dst.mkdir(parents=True,exist_ok=True)
        paths=sorted((original/str(p)).glob('*.npz'))
        with ProcessPoolExecutor(8) as pool:
            jobs=[pool.submit(one,root,p,path,arms) for path in paths]
            for j in jobs:j.result()
        groups={k:[] for k in ('flags','queries','labels','counting')}
        for path in paths:
            with np.load(dst/path.name) as z:
                for k in groups:groups[k].append(z[k])
        f,q,labels,counting=(np.stack(v) for v in groups.values())
        n=len(paths);complete=f.all(-1).astype(int);totals=complete.sum(0);queries=q.sum((0,-2))
        gain=complete[...,movie,None]-complete
        frac=queries[...,0]/queries[...,2]
        fold=gain[:,1,:,1];diff=fold.sum(0)
        idx=np.random.default_rng(p).integers(n,size=(5000,n))
        ci=np.quantile(fold[idx].sum(1),[.025,.975],axis=0)
        checks=dict(absolute=bool((totals[1,:,1,movie]>=.75*n).all()),
            native_gain=bool((diff[:,0]>=4).all() and (ci[0,:,0]>0).all()),
            controls=bool((diff[:,[1,2,4]]>=2).all()),
            query_gain=bool((frac[1,:,1,movie]-frac[1,:,1,0]>=.02).all()),
            retention=bool((gain.sum(0)[0,...,0]>=-2).all() and (gain.sum(0)[:,:,0,0]>=-2).all()))
        if scaled:
            replay=1+arms.index('replay')
            delta=gain.sum(0)
            checks=dict(absolute=checks['absolute'],native_gain=bool((diff[:,0]>=4).all()),
                replay_gain=bool((diff[:,replay]>=2).all() and (ci[0,:,replay]>0).all()),
                controls=checks['controls'],
                retention=all((delta[0,...,ref]>=-2).all() and (delta[:,:,0,ref]>=-2).all() for ref in (0,replay)))
        passed &= all(checks.values())
        banks[p]=dict(attempted=64,verified=n,complete=totals.tolist(),complete_of_attempted=(totals/64).tolist(),
            queries=queries.tolist(),exact_by_pose=q.sum(0).tolist(),labels=labels.sum(0).tolist(),counting=counting.sum(0).tolist(),
            gain=diff.tolist(),interval=ci.tolist(),checks=checks)
    (root/'training.json').write_text(json.dumps(dict(qualified=passed,arms=['original',*arms],banks=banks,
        counting=['increase_by_one','both_counts','both_partitions','comparisons']),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--scaled',action='store_true')
    a=p.parse_args();run(a.root,a.scaled)
