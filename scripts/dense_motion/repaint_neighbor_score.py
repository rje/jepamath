"""Transfer a learned neighbor prior to layouts excluded from its optimization."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import json
from pathlib import Path
import pickle
import numpy as np
import torch
from dense_motion.group_consistency import correct
from dense_motion.repaint_extra_links import forest
from dense_motion.repaint_factorial_score import fresh_rows
from dense_motion.repaint_filmed_neighbors import features
from dense_motion.repaint_neighbor_fit import ARMS,NeighborPrior
from dense_motion.three_cap_assembly import Reject


@lru_cache(maxsize=2)
def models(root,train_banks):
    result={}
    for s in (0,1):
        for arm in ARMS:
            nets=[]
            for p in train_banks:
                net=NeighborPrior()
                net.load_state_dict(torch.load(root/'results'/f'{p}-{s}-{arm}.pt',weights_only=True,map_location='cpu'))
                nets.append(net.eval())
            result[s,arm]=nets
    return result


@torch.inference_mode()
def one(root,panel,c,k):
    torch.set_num_threads(1);ident=panel*1000000+c*200000+k*1000;home=root.parent
    if panel==602:
        try:rows=fresh_rows(home,ident,c,k)
        except Reject:return None
        banks=(509,511)
    else:
        banks=(511 if panel==509 else 509,)
        with gzip.open(home/'repaint-split-ranking'/str(panel)/f'{ident}.pkl.gz','rb') as f:rows=pickle.load(f)
    nets=models(root,banks);flags=np.ones((2,2,2,5),bool);counts=np.zeros((*flags.shape,2),int)
    for (a,q,t,s,d,w),row in rows.items():
        edges=row['logits'][1]>0
        tree=forest(row['n'],row['pair'],np.argsort(row['x'][:,0],kind='stable'))
        v=torch.from_numpy(features(row));allow=[np.ones(len(edges),bool),tree]
        for arm in ARMS:
            # Pool logits before applying the same zero threshold on fresh movies.
            preds=[net(v).numpy() for net in nets[s,arm]]
            allow.append(np.mean(preds,axis=0)>0)
        for j,keep in enumerate(allow):
            flags[a,s,q,j]&=correct(row,edges&keep)
            counts[a,s,q,j]+=[keep.sum(),len(keep)]
    if panel!=602:
        with np.load(home/'repaint-foreground-coverage'/str(panel)/f'{ident}.npz') as z:
            np.testing.assert_array_equal(flags[...,0],z['flags'][...,3])
    return flags,counts


def bank(root,panel):
    ranks=16 if panel==602 else 24
    with ProcessPoolExecutor(10) as pool:
        jobs=[pool.submit(one,root,panel,c,k) for c,k in np.ndindex(4,ranks)]
        results=[j.result() for j in jobs]
    flags=np.zeros((len(results),2,2,2,5),bool);counts=np.zeros((*flags.shape[1:],2),int)
    valid=np.array([v is not None for v in results])
    for i in np.flatnonzero(valid):
        flags[i]=results[i][0];counts+=results[i][1]
    if panel!=602:
        ref=json.loads((root.parent/'repaint-split-ranking'/f'links-{panel}.json').read_text())
        np.testing.assert_array_equal(flags[...,1].sum(0),np.array(ref['complete'])[...,1])
    np.savez_compressed(root/f'{panel}-layouts.npz',flags=flags,valid=valid,counts=counts)
    return flags,valid


def screen(root):
    verdict=[True,True];gaps=[[],[]];totals=[];panels={}
    for panel in (509,511):
        flags,valid=bank(root,panel);total=flags.sum(0);totals.append(total)
        panels[panel]=dict(verified=int(valid.sum()),complete=total.tolist())
        for j in (0,1):
            take=total[...,2+j];dense=take-total[...,0];shuf=take-total[...,4]
            gaps[j].append(take[0,:,1]-total[0,:,1,1])
            verdict[j]&=bool((take>=72).all() and (dense[1]>=-2).all() and
                             (dense[0,:,1]>=6).all() and (shuf[0,:,1]>=4).all())
    for j in (0,1):verdict[j]&=bool((np.mean(gaps[j],axis=0)>=-4).all())
    ranks=[(int(np.min(np.stack(totals)[...,2+j])),int(np.stack(totals)[:,0,:,1,2+j].sum()),j)
           for j in (0,1) if verdict[j]]
    selected=ARMS[max(ranks)[2]] if ranks else None
    out=dict(qualifies=bool(ranks),selected=selected,eligible=verdict,arms=['dense','spatial',*ARMS],banks=panels)
    (root/'training.json').write_text(json.dumps(out,indent=2)+'\n')


def confirm(root):
    decision=json.loads((root/'training.json').read_text());assert decision['qualifies']
    j=2+ARMS.index(decision['selected']);flags,valid=bank(root,602);score=flags.sum(0);chosen=score[...,j]
    ok=valid.sum()>=61 and (chosen>=48).all()
    out=dict(verified=int(valid.sum()),selected=decision['selected'],arms=decision['arms'],complete=score.tolist(),contrasts={})
    ids=np.random.default_rng(602).integers(64,size=(10000,64))
    for other in (0,1,4):
        diff=flags[...,j].astype(int)-flags[...,other];gain=diff.sum(0)
        lo,hi=np.quantile(diff[ids].sum(1),[.025,.975],axis=0)
        if other in (0,4):ok &= (gain[0,:,1]>=4).all() and (lo[0,:,1]>0).all()
        if other==0:ok &= (gain[1]>=-2).all()
        out['contrasts'][decision['arms'][other]]=dict(gain=gain.tolist(),lower=lo.tolist(),upper=hi.tolist())
    out['qualifies']=bool(ok)
    (root/'602.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--confirm',action='store_true');a=p.parse_args()
    (confirm if a.confirm else screen)(a.root)
