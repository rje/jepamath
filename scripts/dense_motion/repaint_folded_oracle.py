"""Separate possible-connection mistakes from active-motion mistakes on folded chains."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.connector_coat_data import painted_owners
from dense_motion.group_consistency import correct
from dense_motion.native_marker_recovery import readers
from dense_motion.passive_proposal_ceiling import outcome
from dense_motion.repaint_factorial_teaching import ordinary_rows
from dense_motion.repaint_filmed_neighbors import features,start_prior,end_prior
from dense_motion.repaint_neighbor_score import models
from dense_motion.repaint_scale_displacement import owners
from dense_motion.sideways_contact_transfer import coatings,render,settings
from dense_motion.two_weak_probes import components


@torch.inference_mode()
def layout(root,p,c,k):
    torch.set_num_threads(1);home=root.parent;ident=p*1000000+c*200000+k*1000
    assert (home/'repaint-folded-clearance'/str(p)/f'{ident}.npz').exists()
    prior_root=home/'repaint-filmed-neighbors';selected=json.loads((prior_root/'training.json').read_text())['selected']
    priors=models(prior_root,(509,511));heads,cuts=readers(home)
    flags=np.ones((2,2,2,2,5,2),bool);errors=np.zeros((*flags.shape,4),int);labels=np.zeros((2,2,2,2,2,3),int)
    for g,a,q,t in np.ndindex(2,2,2,2):
        paint=settings(101+c,k,4,True);coat=coatings(ident,c,k,True)[q]
        renderer=partial(render,sign=t,strength=(.48,.96)[a],early_rotation=True,
                         chain_arrangement=('open','folded')[g],fold_clearance=True)
        film=renderer(ident,c,k,4,paint,coat);truth=owners(film)
        if truth is None:truth=painted_owners(film,ident,c,k,paint,coat,renderer)
        assert (truth>=0).all()
        rows={(s,d,w):v for s,d,w,v in ordinary_rows(film,truth,home)}
        nw=len(film['movies']);freq=(truth[0,:,:,None]==truth[0,:,None,:]).mean(0)
        for s in (0,1):
            first=[rows[s,0,w] for w in range(nw)];potential,valid=start_prior(first)
            for d,w in np.ndindex(2,nw):
                row=rows[s,d,w];edges=heads[s](torch.from_numpy(row['x'])).numpy()>(cuts[s] if a else 0.)
                x=torch.from_numpy(features(row));pred=np.mean([net(x).numpy() for net in priors[s,selected]],axis=0)>0
                allowed,known=(potential,valid) if d==0 else end_prior(row,freq)
                observed=np.isfinite(row['y']);physical=len(set(row['tr']))
                labels[g,a,s,q,d]+=[len(edges),known.sum(),observed.sum()]
                arms=(edges,edges&pred,edges&(~known|allowed),np.where(observed,row['y']==0,edges))
                for j,decision in enumerate(arms):
                    good=correct(row,decision);num=components(row['n'],row['pair'][decision])[0]
                    flags[g,a,s,q,j,d]&=good
                    status=0 if good else (1 if num<physical else (2 if num>physical else 3))
                    errors[g,a,s,q,j,d,status]+=1
                flags[g,a,s,q,4,d]&=correct(row,edges) or outcome(row)=='possible'
    return flags,errors,labels


def run(root):
    yes=True;active=True;out={}
    for p in (604,608):
        with ProcessPoolExecutor(8) as pool:
            jobs=[pool.submit(layout,root,p,c,k) for c,k in np.ndindex(4,2)]
            flags,errors,coverage=map(np.stack,zip(*(j.result() for j in jobs)))
        score=flags.all(-1).sum(0);gain=score[1,0,:,1,2]-score[1,0,:,1,1]
        yes &= bool((score[1,...,2]>=6).all() and (gain>=4).all())
        active &= bool((score[1,...,3]>=6).all())
        out[p]=dict(complete=score.tolist(),endpoint=flags.sum(0).tolist(),query_errors=errors.sum(0).tolist(),
                    labels=coverage.sum(0).tolist())
    (root/'result.json').write_text(json.dumps(dict(qualifies_appearance_only=yes,active_labels_meet_absolute=active,panels=out,
                 arms=['dense','learned_prior','filmed_possible','filmed_active','graph_ceiling'],
                 errors=['right','undercount','overcount','wrong_membership_only'],label_counts=['candidate','possible_known','active_known']),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);a=parser.parse_args();a.root.mkdir(exist_ok=True);run(a.root)
