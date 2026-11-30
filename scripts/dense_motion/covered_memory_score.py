"""Compare native grouping and supplied visits through a previously fitted location memory."""
import argparse
from collections import Counter
from itertools import permutations,product
from pathlib import Path
import json
import numpy as np
import torch
from dense_motion.revisit_fit import predict,features
from dense_motion.three_covers import remember
from dense_motion.common_motion_score import TOTALS,draws,describe


def histories(k):
    ids=[];routes=[];values=[]
    for last_site,reverse,first_form,last_form in product((0,1),repeat=4):
        other=1-last_site
        pair=[]
        initial_values=(2,1) if reverse else (1,2)
        for high in (0,1):
            first_sites=tuple(other if n==high+1 else last_site for n in initial_values)
            route=(*first_sites,last_site,last_site);nums=(*initial_values,k,k)
            forms=(first_form,first_form,last_form,last_form)
            trial=tuple(4*j+(0 if n==1 else 3 if n==3 else 1+f) for j,n,f in zip(route,nums,forms,strict=True))
            assert sum({j:n for j,n in zip(route,nums,strict=True)}.values())==k+1+high
            pair.append(trial);routes.append(route);values.append(nums)
        assert pair[0][2:]==pair[1][2:]
        ids.extend(pair)
    for z in (routes,values):
        assert Counter(z[::2])==Counter(z[1::2])
    return np.array(ids),np.array(routes),np.array(values)


def memory(p,x,xy,mode='learn'):
    feats=features(np.concatenate([x[...,None],xy/32],axis=-1))
    return predict(torch.from_numpy(p),torch.from_numpy(feats),mode).numpy()


def metrics(p,k,rd):
    v=p.reshape(len(p),-1,2);truth=np.array([k+1,k+2]);hit=abs(v-truth)<.5
    return dict(joint=describe(hit.all(2).mean(1),rd),direct=describe(hit.mean((1,2)),rd),
                contrast=describe((abs(v[:,:,1]-v[:,:,0]-1)<.5).mean(1),rd))


def score(root,panel=431,home=None):
    home=root.parent if home is None else home
    folds=[np.load(root/f'cell-{c}.npz') for c in range(4)]
    z={k:np.concatenate([d[k] for d in folds]) for k in folds[0].files}
    assert len(set(z['ids']))==64 and np.all(z['ids']//1000000==panel)
    weights=np.load(home/'revisit-gate/results/weights.npz')
    out={};gates={};evidence={};archive={'ids':z['ids']}
    for q,s in product((0,1),(0,1)):
        idx=(np.arange(64)%2)==q;counts=z['counts'][idx,s];loc=z['locations'][idx,s]
        rd=draws(4,8,431225)
        visit_ok=counts==np.tile(TOTALS,2)
        intra=np.linalg.norm(loc[:,:,None,:]-loc[:,None,:,:],axis=-1)
        same=np.repeat([0,1],4)
        agreement=(intra<=12)==(same[:,None]==same[None,:])
        evidence[f'{q}_{s}']=dict(visit_correct=describe(visit_ok.mean(1),rd),
            all_visits_correct=describe(visit_ok.all(1),rd),site_distance_match=describe(agreement.all((1,2)),rd),
            by_site_world=[describe(x,rd) for x in visit_ok.T])
        for k in (1,2,3):
            ix,routes,numbers=histories(k);L=len(counts);N=len(ix)
            actual=counts[:,ix].reshape(-1,4);xy=loc[:,ix].reshape(-1,4,2)
            known=np.broadcast_to(numbers,(L,*numbers.shape)).reshape(-1,4)
            x=weights[f'{s}_supplement'];p={
                'learned':memory(x,actual,xy),'supplied':memory(x,known,xy),
                'stationary':memory(weights[f'{s}_stationary'],actual,xy),
                'first':memory(weights[f'{s}_first'],actual,xy,'first'),
                'latest':np.array([remember(v,l)[0] for v,l in zip(actual,xy,strict=True)]),
                'supplied_latest':np.array([remember(v,l)[0] for v,l in zip(known,xy,strict=True)]),
                'visit_sum':actual.sum(1),'last_view':actual[:,-1]}
            key=f'{q}_{s}_{k}'
            for name,v in p.items():
                a=archive[key+'_'+name]=v.reshape(L,N)
                out[key+'_'+name]=metrics(a,k,rd)
            target=np.array([k+1,k+2])
            def joint(a):
                return (abs(a.reshape(L,-1,2)-target)<.5).all(2).mean(1)
            allshuffle=[joint(memory(x,actual,xy[:,perm])) for perm in permutations(range(4))]
            diff=describe(joint(p['learned'])-np.mean(allshuffle,axis=0),rd)
            v=out[key+'_learned'];v['location_shuffle_drop']=diff
            gates[key]=bool(v['joint'][0]>=.75 and v['direct'][0]>=.85 and v['contrast'][0]>=.75 and diff[0]>=.15)
    np.savez_compressed(root/'layouts.npz',**archive)
    (root/'summary.json').write_text(json.dumps(dict(systems=out,gates=gates,evidence=evidence),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();score(a.root)
