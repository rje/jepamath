"""Check whether contact films add usable nonlocal labels to ordinary-video grouping."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.group_consistency import correct
from dense_motion.local_contact import partition
from dense_motion.repaint_extra_links import forest
from dense_motion.repaint_folded_contact import one
from dense_motion.repaint_folded_transfer import trained,load_rows
from dense_motion.two_weak_probes import components


def witness(observations,key,cut):
    (plus,y),(minus,ym)=[observations[(*key,sign)] for sign in (1,-1)]
    np.testing.assert_array_equal(y,ym)
    pairs,first,_=partition(plus,cut)
    second=partition(minus,cut)[1]
    self_ok=(np.diag(plus)>cut)&(np.diag(minus)>cut)
    return pairs,first,(first==second)&self_ok[pairs].all(1),y


@torch.inference_mode()
def audit(root,p,c,k):
    observations=one(root,p,c,k,return_responses=True)
    home=root.parent;ident=p*1000000+c*200000+k*1000
    archive=load_rows(home/'repaint-folded-teaching'/str(p)/f'{ident}.pkl.gz')
    cuts=json.loads((home/'contact-unscreened-507/first-cuts.json').read_text())['all']
    score=np.ones((2,2,2,5),bool);queries=np.zeros((*score.shape,3),int)
    coverage=np.zeros((2,2,2,2,2,3),int);candidates=np.zeros((2,2,2,2),int)
    for g,s,q,w in np.ndindex(2,2,2,8):
        net,=trained(home/'repaint-folded-teaching',(614 if p==612 else 612,),s,'material')
        pairs,on,known,y=witness(observations,(g,s,q,w),cuts[str(s)])
        _,shuffled,shuffle_known,_=witness(observations,(g,s,q,(w+1)%8),cuts[str(s)])
        physical=np.isfinite(y);same=y==0
        row=archive[g,0,q,0,s,0,w]
        direct=set(map(tuple,row['pair']));far=np.array([tuple(edge) not in direct for edge in pairs],bool)
        for local,mask in enumerate((~far,far)):
            candidates[g,s,q,local]+=mask.sum()
            for target in (0,1):
                eligible=mask&physical&(same==bool(target))
                ok=eligible&known
                coverage[g,s,q,local,target]+=[eligible.sum(),ok.sum(),(ok&(on==same)).sum()]
        for t in (0,1):
            r=archive[g,0,q,t,s,0,w]
            np.testing.assert_array_equal(row['pair'],r['pair'])
            material=net(torch.from_numpy(r['prior_x'])).numpy()
            possible=forest(r['n'],r['pair'],np.argsort(-material,kind='stable'))
            edge=r['frozen_join']&possible
            _,groups=components(r['n'],r['pair'][edge])
            reference=groups[pairs[:,0]]==groups[pairs[:,1]]
            target_row=dict(r,pair=pairs)
            arms=(reference, np.where(known&~far,on,reference), np.where(known&far,on,reference),
                  np.where(known,on,reference),np.where(shuffle_known,shuffled,reference))
            for j,v in enumerate(arms):
                exact=correct(target_row,v)
                count=components(r['n'],pairs[v])[0]
                score[g,s,q,j]&=exact
                queries[g,s,q,j]+=[exact,count==len(set(r['tr'])),1]
    return score,queries,coverage,candidates


def study(root):
    assert json.loads((root/'620.json').read_text())['qualifies']
    extra=json.loads((root.parent/'repaint-folded-teaching/pose-swap-layouts.json').read_text())
    results={};global_ok=True;nonlocal_case=np.ones((2,2),bool)
    for p in (612,614):
        layouts=list(np.ndindex(4,2))+[tuple(v) for v in extra[str(p)]]
        with ProcessPoolExecutor(8) as pool:
            jobs=[pool.submit(audit,root,p,c,k) for c,k in layouts]
            f,queries,cov,candidates=map(np.stack,zip(*(job.result() for job in jobs)))
        totals=cov.sum(0);pooled=totals.sum(-2)
        agree=pooled[...,2]/pooled[...,1].clip(1);visibility=pooled[...,1]/pooled[...,0].clip(1)
        support=(cov[:,1,:,:,1,:,1].sum(2)>0).sum(0)
        gain=(~f[:,1,...,1]&f[:,1,...,3]).sum(0)
        other=(~f[:,1,...,0]&f[:,1,...,2]).sum(0)
        score=f.sum(0)
        nonlocal_case[0]&=(gain>=2).all(0)
        nonlocal_case[1]&=(other>=2).all(0)
        global_ok&=bool((agree[1]>=.95).all() and (visibility[1,:,:,1]>=.80).all() and
                        (support>=8).all() and (score[1,...,3]-score[1,...,4]>=4).all())
        results[p]=dict(complete=score.tolist(),queries=queries.sum(0).tolist(),
               coverage=totals.tolist(),candidates=candidates.sum(0).tolist(),nonlocal_class_layouts=support.tolist(),
               rescued_all_vs_near=gain.tolist(),lost_all_vs_near=(f[:,1,...,1]&~f[:,1,...,3]).sum(0).tolist(),
               rescued_far_vs_baseline=other.tolist(),lost_far_vs_baseline=(f[:,1,...,0]&~f[:,1,...,2]).sum(0).tolist())
    (root/'nonlocal-teaching.json').write_text(json.dumps(dict(qualifies=bool(global_ok and nonlocal_case.any()),banks=results,
        arms=['ordinary','near_contact','nonlocal_contact','all_contact','wrong_world'],
        coverage_order=['witnessed','contact_comparable','agreement']),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    study(p.parse_args().root)
