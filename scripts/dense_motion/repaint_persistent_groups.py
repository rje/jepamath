"""Test persistence of observed groups under two distinct ordinary release histories."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from dense_motion.group_consistency import correct
from dense_motion.native_forecast_groups import pair_features
from dense_motion.native_marker_recovery import nearby_pairs,readers
from dense_motion.motion_evidence_held import window
from dense_motion.repaint_extra_links import forest
from dense_motion.repaint_folded_predict import observe
from dense_motion.repaint_folded_transfer import load_rows,trained
from dense_motion.sideways_contact_transfer import render,settings,coatings
from dense_motion.two_weak_probes import components


def reading(home,film,w,s,head):
    centers,weighted,_=observe(home,film['movies'][w],film['empty'],window(film),s)
    pair=nearby_pairs(centers[0])
    x=pair_features(centers,0,pair)[0]
    x[:,1:9]=pair_features(weighted,0,pair,match_positions=centers)[0][:,1:9]
    sensed=head(torch.from_numpy(x)).numpy()>0
    final=None
    if all(len(pos)==len(centers[0]) for pos in centers):
        order=np.arange(len(centers[0]))
        for i in range(1,len(centers)):
            cost=((centers[i-1][order][:,None]-centers[i][None,:])**2).sum(-1)
            _,order=linear_sum_assignment(cost)
        final=np.argsort(order)
    return pair,sensed,final


@torch.inference_mode()
def one(root,p,path):
    torch.set_num_threads(1)
    dest=root/str(p)/path.name
    if dest.exists():return
    home=root.parent;source=home/'repaint-folded-teaching'
    ident=int(path.stem);c,k=divmod((ident-p*1000000)//1000,200)
    archive=load_rows(source/str(p)/f'{ident}.pkl.gz');movement,_=readers(home)
    flags=np.ones((2,2,2,2,5),bool);queries=np.zeros((*flags.shape,4),int)
    edge_counts=np.zeros((*flags.shape,4),int);coverage=np.zeros((2,2,2,2),int)
    for g,q in np.ndindex(2,2):
        args=(ident,c,k,4,settings(101+c,k,4,False),coatings(ident,c,k,False)[q])
        clips={}
        for t,rev in np.ndindex(2,2):
            f=render(*args,sign=t,strength=.48,early_rotation=True,chain_arrangement=('open','folded')[g],
                    fold_clearance=True,reverse_last_release=bool(rev))
            clips[t,rev]=f
            np.testing.assert_array_equal(clips[0,0]['movies'][:,0],f['movies'][:,0])
        for s in (0,1):
            net,=trained(source,(614 if p==612 else 612,),s,'material')
            obs={(t,rev,w):reading(home,clips[t,rev],w,s,movement[s]) for t,rev,w in np.ndindex(2,2,8)}
            for t,w in np.ndindex(2,8):
                pairs,regular,tr=obs[t,0,w]
                start=archive[g,0,q,t,s,0,w];end=archive[g,0,q,t,s,1,w]
                np.testing.assert_array_equal(start['pair'],pairs)
                np.testing.assert_array_equal(start['frozen_join'],regular)
                alt=[]
                for key in ((t,1,w),(1-t,0,w),(t,1,(w+1)%8)):
                    pp,sensed,_=obs[key]
                    np.testing.assert_array_equal(pairs,pp)
                    alt.append(sensed)
                edited,turn,shuffled=alt
                arms=(regular,edited,regular&turn,regular&edited,regular&shuffled)
                coverage[g,s,q]+=[tr is not None,1]
                for j in (0,1):
                    start_mask=np.ones(len(pairs),bool)
                    end_mask=np.ones(len(end['pair']),bool)
                    if j:
                        for row,v in ((start,start_mask),(end,end_mask)):
                            logits=net(torch.from_numpy(row['prior_x'])).numpy()
                            v[:]=forest(row['n'],row['pair'],np.argsort(-logits,kind='stable'))
                    for a,decision in enumerate(arms):
                        edges=decision&start_mask
                        n,group=components(start['n'],pairs[edges])
                        if tr is None:
                            endpoint=end;finish=end['frozen_join']&end_mask
                        else:
                            terminal_group=group[tr]
                            every_pair=np.transpose(np.triu_indices(end['n'],1))
                            endpoint=dict(end,pair=every_pair)
                            finish=terminal_group[every_pair[:,0]]==terminal_group[every_pair[:,1]]
                        for row,selected in ((start,edges),(endpoint,finish)):
                            count=components(row['n'],row['pair'][selected])[0]
                            exact=correct(row,selected);actual=len(set(row['tr']))
                            flags[g,s,q,j,a]&=exact
                            queries[g,s,q,j,a]+=[exact,count==actual,count<actual,1]
                        # The filmed endpoint labels are evaluation-only. Count direct
                        # movement decisions on the candidates that this graph permits.
                        lab=start['active_y'];known=np.isfinite(lab)&start_mask
                        for truth in (0,1):
                            valid=known&(lab==truth)
                            edge_counts[g,s,q,j,a,2*truth:2*truth+2]+=[valid.sum(),(valid&(decision==bool(truth))).sum()]
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,flags=flags,queries=queries,coverage=coverage,edge_counts=edge_counts)
    tmp.replace(dest)


def study(root):
    src=root.parent/'repaint-folded-reversal'
    assert json.loads((src/'audit.json').read_text())['qualifies_mechanism']
    verdict=np.ones(2,bool);banks={}
    for p in (612,614):
        folder=root/str(p);folder.mkdir(parents=True,exist_ok=True)
        paths=sorted((src/str(p)).glob('*.npz'))
        with ProcessPoolExecutor(10) as pool:
            jobs=[pool.submit(one,root,p,path) for path in paths]
            for job in jobs:job.result()
        results={k:[] for k in ('flags','queries','coverage','edge_counts')}
        for path in paths:
            with np.load(folder/path.name) as z:
                for key in results:results[key].append(z[key])
        f,query,cov,edges=[np.stack(v) for v in results.values()]
        n=len(paths);score=f.sum(0);coverage=cov.sum(0)
        controls=f[:,1,:,0][:,:,:,[0,1,2,4]]
        diff=f[:,1,:,0,:,3,None].astype(int)-controls
        sample=np.random.default_rng([p,623]).integers(n,size=(10000,n))
        ci=np.quantile(diff[sample].sum(1),[.025,.975],axis=0)
        for j in (0,1):
            take=score[...,j,3]
            verdict[j]&=((take>=.75*n).all() and (diff.sum(0)[:,j]>=4).all() and (ci[0,:,j]>0).all()
                         and (take[0]>=score[0,...,j,0]-2).all()
                         and (coverage[1,:,:,0]/coverage[1,:,:,1]>=.85).all())
        banks[p]=dict(original_attempts=64,paired_verified=n,complete=score.tolist(),queries=query.sum(0).tolist(),
               coverage=coverage.tolist(),edges=edges.sum(0).tolist(),gains=diff.sum(0).tolist(),lower=ci[0].tolist(),upper=ci[1].tolist())
    (root/'result.json').write_text(json.dumps(dict(qualified=verdict.tolist(),banks=banks,
        arms=['original','reversed','opposite_turn','two_release_directions','wrong_world'],
        graphs=['all_candidates','material_forest'],query_counts=['exact','right_count','undercount','queries'],
        edge_counts=['true_split','correct_split','true_join','correct_join']),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    study(p.parse_args().root)
