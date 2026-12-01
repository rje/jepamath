"""Test paired repaints as a teacher for ordinary single-movie movement."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch

from dense_motion.group_consistency import correct
from dense_motion.motion_evidence_held import window
from dense_motion.native_marker_recovery import nearby_pairs
from dense_motion.repaint_extra_links import forest
from dense_motion.repaint_folded_predict import observe
from dense_motion.repaint_folded_transfer import load_rows,trained
from dense_motion.sideways_contact_transfer import render,settings,coatings


def correspondence(dst,src,dp,sp):
    cost=cdist(dst,src)
    a,b=linear_sum_assignment(cost)
    codes={int(i):int(j) for i,j in zip(a,b) if cost[i,j]<=2.5}
    lookup={tuple(edge):i for i,edge in enumerate(sp)}
    return np.array([lookup.get(tuple(sorted((codes.get(int(i),-1),codes.get(int(j),-1)))),-1)
                     for i,j in dp],int)


@torch.inference_mode()
def one(root,p,ident):
    torch.set_num_threads(1)
    out=root/f'{ident}.npz'
    if out.exists():
        return
    home=root.parent;source=home/'repaint-folded-teaching'
    archive=load_rows(source/str(p)/f'{ident}.pkl.gz')
    c,k=divmod((ident-p*1000000)//1000,200)
    shape=(2,2,2,2,4)
    complete=np.ones(shape,bool);queries=np.zeros((*shape,2),int)
    labels=np.zeros((2,2,2,4,4),int);coverage=np.zeros((2,2,2,2),int)
    for g,t in np.ndindex(2,2):
        films=[render(ident,c,k,4,settings(101+c,k,4,False),coat,sign=t,strength=.48,
               chain_arrangement=('open','folded')[g],early_rotation=True,fold_clearance=True,isolated_cap_masks=True,record_positions=True)
               for coat in coatings(ident,c,k,False)]
        for key in ('world_positions','isolated_cap_masks'):
            np.testing.assert_array_equal(films[0][key],films[1][key])
        for f in films:
            assert (f['movies'][:,0]==f['movies'][0,0]).all()
        for s in (0,1):
            centers=[observe(home,f['movies'][0],f['empty'],window(f),s)[0][0] for f in films]
            net,=trained(source,(1226-p,),s,'material')
            for q in (0,1):
                other=1-q
                dp,sp=nearby_pairs(centers[q]),nearby_pairs(centers[other])
                idx=correspondence(centers[q],centers[other],dp,sp)
                hit=idx>=0
                for w in range(8):
                    row=archive[g,0,q,t,s,0,w];source_row=archive[g,0,other,t,s,0,w]
                    wrong_row=archive[g,0,other,t,s,0,(w+1)%8]
                    for data,pair in ((row,dp),(source_row,sp),(wrong_row,sp)):
                        np.testing.assert_array_equal(data['pair'],pair)
                    np.testing.assert_array_equal(row['tr'][:,None]==row['tr'],source_row['tr'][:,None]==source_row['tr'])
                    decision=row['frozen_join']
                    transfer=decision.copy();transfer[hit]=source_row['frozen_join'][idx[hit]]
                    wrong=decision.copy();wrong[hit]=wrong_row['frozen_join'][idx[hit]]
                    y=row['prior_y'];active=row['active_y'];known=np.isfinite(active)
                    evidence=net(torch.from_numpy(row['prior_x'])).numpy()
                    order=np.argsort(-evidence,kind='stable')
                    tier=np.where(y==1,0,np.where(y==0,2,1))
                    perfect_order=np.lexsort((np.arange(len(dp)),-evidence,tier))
                    coverage[g,s,q]+=[hit.sum(),len(hit)]
                    for a,pick in enumerate((decision,transfer,wrong,np.where(known,active==1,decision))):
                        labels[g,s,q,a]+=[(active==0).sum(),((active==0)&~pick).sum(),
                                          (active==1).sum(),((active==1)&pick).sum()]
                        for j,ranks in enumerate((order,perfect_order)):
                            win=correct(row,forest(row['n'],dp,ranks)&pick)
                            complete[g,s,q,j,a]&=win
                            queries[g,s,q,j,a]+=[win,1]
    tmp=out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,complete=complete,queries=queries,coverage=coverage,labels=labels)
    tmp.replace(out)


def run(root):
    root.mkdir(exist_ok=True)
    ids=json.loads((root.parent/'repaint-folded-patch/layout-ids.json').read_text())
    banks={};passed=True
    for p,values in ids.items():
        with ProcessPoolExecutor(6) as pool:
            jobs=[pool.submit(one,root,int(p),i) for i in values]
            for job in jobs:
                job.result()
        data={k:[] for k in ('complete','queries','coverage','labels')}
        for i in values:
            with np.load(root/f'{i}.npz') as z:
                for k in data:
                    data[k].append(z[k])
        counts,queries,cov,labels=(np.sum(items,axis=0) for items in data.values())
        cell=counts[1,:,1,1]
        ok=bool((cell[:,1]>=6).all() and (cell[:,1]-cell[:,0]>=2).all() and
                (cell[:,1]-cell[:,2]>=4).all() and (cov[1,:,1,0]>=.9*cov[1,:,1,1]).all()
                and (queries[1,:,1,0,1,0]>=queries[1,:,1,0,0,0]).all())
        passed &= ok
        banks[p]=dict(qualifies=ok,complete=counts.tolist(),queries=queries.tolist(),
                      coverage=cov.tolist(),active_label_accuracy=labels.tolist())
    (root/'result.json').write_text(json.dumps(dict(qualified=passed,ids=ids,banks=banks,
        arms=['native','matched_repaint','wrong_world_repaint','filmed_active'],
        graphs=['material','corrected_possible'],labels=['split','split_correct','join','join_correct']),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root)
