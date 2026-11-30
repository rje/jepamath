"""Evaluate close-scene grouping and separating-motion retention on complete frozen pipelines."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch
from dense_motion.crowded_binding_data import candidates
from dense_motion.crowded_binding_fit import ARMS,model,input_arm,permutation
from dense_motion.two_groups_score import greedy,score_scene,model as old_model
from dense_motion.two_groups import WORLDS
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe


@torch.inference_mode()
def decisions(nets,pts,physical,original,world=None,details=None):
    n,pairs,X=candidates(pts)
    if world is None:world=(1,)*(len(physical)//2)
    old,_,_=score_scene(pts,physical,original,world)
    result={key:old[key] for key in ('native','near','mixed','oracle','static')}
    cross={}
    start=pts[0,:n]
    dist=cdist(start,physical)
    a,b=linear_sum_assignment(dist)
    mapping={int(i):int(j) for i,j in zip(a,b,strict=True) if dist[i,j]<=4}
    for key,net in nets.items():
        for view in ('full','static'):
            name=key if view=='full' else key+'_static'
            edges=[]
            if pairs:
                x=input_arm(torch.from_numpy(np.stack(X)),key)
                if view=='static':x=x[:,:1].expand_as(x).contiguous()
                scores=torch.zeros(len(x))
                for sw1 in (False,True):
                    for sw2 in (False,True):
                        v=permutation(x,torch.full((len(x),),sw1),torch.full((len(x),),sw2))
                        scores+=.25*net(v).flatten().sigmoid()
                edges=[(float(t),i,j) for (i,j),t in zip(pairs,scores,strict=True) if t<.5]
            picked=greedy(edges)
            result[name]=n-len(picked)
            cross[name]=any(i in mapping and j in mapping and mapping[i]//2!=mapping[j]//2 for i,j in picked)
            if details is not None and view=='full':
                actual={tuple(sorted((mapping[i],mapping[j]))) for i,j in picked if i in mapping and j in mapping}
                rigid={(2*j,2*j+1) for j in range(len(world)) if world[j]==0}
                details[key]=dict(mapped_start=n==len(mapping)==len(physical),
                                  missed_rigid=len(rigid-actual),required=len(rigid),edges=picked)
            if view=='full':
                allowed=[e for e in edges if e[1] in mapping and e[2] in mapping and
                         mapping[e[1]]//2==mapping[e[2]]//2]
                result[name+'_known_pairs']=n-len(greedy(allowed)) if n==len(mapping)==len(physical) else np.nan
    return result,cross


def load_models(root):
    old={};new={}
    for s in (0,1):
        old[s]={};new[s]={}
        for k,n in [('plain','raw_plain'),('mixed','raw_mixed'),('bearing','bearing_mixed')]:
            net=old_model().eval()
            net.load_state_dict(torch.load(root.parent/'rotation-lesson/results'/f'{s}-{n}.pt',map_location='cpu',weights_only=True))
            old[s][k]=net
        for k in ARMS:
            net=model().eval()
            net.load_state_dict(torch.load(root/'results'/f'{s}-{k}.pt',map_location='cpu',weights_only=True))
            new[s][k]=net
    return old,new


def run(root):
    old,new=load_models(root)
    systems={};diagnostics={};effects={};gates={};archives={}
    for name,folder,base in [('new',root/'replay',410),('retention',root.parent/'independent-groups/apart',408)]:
        rd=draws(4,16,base*1000+929)
        ids=[];allp={};cross={}
        for c in range(4):
            bank=np.load(folder/f'cell-{c}.npz')
            for rank,ident in enumerate(bank['ids']):
                ids.append(ident)
                for s in (0,1):
                    for d,space in enumerate(('distant','close')):
                        p=[];e=[]
                        for w in range(4):
                            counts,errors=decisions(new[s],bank[f'{s}_{rank}'][0,d,w],
                                                    bank['physical'][rank,d,w],old[s])
                            p.append(counts);e.append(errors)
                        pre=f'{s}_{space}_'
                        for k in p[0]:allp.setdefault(pre+k,[]).append([v[k] for v in p])
                        for k in e[0]:cross.setdefault(pre+k,[]).append(np.mean([v[k] for v in e]))
        assert len(set(ids))==64 and np.all(np.array(ids)//1000000==base)
        truth=np.array([2,3,3,4]);hit={}
        archives[name+'_ids']=ids
        for k,arr in allp.items():
            a=np.asarray(arr);ok=a==truth;hh=hit[k]=ok.all(1).astype(float)
            v=systems[name+'_'+k]=dict(direct=describe(ok.mean(1),rd),all_worlds=describe(hh,rd))
            for i,j in [(0,1),(0,2),(1,3),(2,3)]:
                v[f'unit_{i}_{j}']=describe(a[:,j]-a[:,i]==1,rd)
            if k in cross:diagnostics[name+'_'+k]=describe(np.array(cross[k]),rd)
            if name=='new' and k.endswith(('pair_future','context_future')):
                gates[name+'_'+k]=v['direct'][0]>=.85 and v['all_worlds'][0]>=.75 and min(v[m][0] for m in v if m.startswith('unit_'))>=.75
            archives[name+'_'+k]=a
        for s in (0,1):
            pre=f'{s}_close_'
            for arm in ('pair','context'):
                measure=hit[pre+arm+'_future']
                other=hit[pre+arm+'_shuffled'] if name=='new' else hit[pre+'mixed']
                effect=effects[name+'_'+pre+arm]=describe(measure-other,rd)
                gates[name+'_'+pre+arm+'_effect']=(effect[0]>=.15 and effect[1]>0) if name=='new' else effect[0]>=-.05
            effects[name+'_'+pre+'context_minus_pair']=describe(hit[pre+'context_future']-hit[pre+'pair_future'],rd)
    np.savez_compressed(root/'layouts.npz',**archives)
    (root/'summary.json').write_text(json.dumps(dict(systems=systems,cross_merges=diagnostics,
                    effects=effects,gates=gates,qualify=all(gates.values())),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
