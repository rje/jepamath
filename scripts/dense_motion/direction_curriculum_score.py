"""Evaluate matched direction and group-count exposure, and prior-geometry retention."""
import argparse,json
from itertools import product
from pathlib import Path
import numpy as np
import torch
from dense_motion.crowded_binding_data import candidates
from dense_motion.crowded_binding_fit import model,permutation
from dense_motion.direction_curriculum_fit import ARMS
from dense_motion.rigid_distance import variation
from dense_motion.two_groups_score import greedy
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe


@torch.inference_mode()
def batch_scores(net,features,still=False):
    out=[]
    for x in torch.from_numpy(features).split(1024):
        if still:x=x[:,:1].expand_as(x).contiguous()
        pred=torch.zeros(len(x))
        for a,b in product((False,True),repeat=2):
            pred+=.25*net(permutation(x,torch.full((len(x),),a),torch.full((len(x),),b))).flatten().sigmoid()
        out.extend(pred.numpy())
    return np.array(out)


def read_clips(root,old,s,n,base=414,resident=None):
    ids=[];blocks=[];features=[]
    for c in range(4):
        z=np.load(root/f'cell-{c}.npz')
        for k,ident in enumerate(z['ids']):
            ids.append(ident)
            clip=z[f'{s}_{k}'][0,1] if old else z[f'{s}_{resident or n}_{k}']
            for frames in clip:
                count,pairs,x=candidates(frames)
                blocks.append((count,pairs,len(features)))
                features.extend(x)
    assert len(set(ids))==64 and all(i//1000000==(410 if old else base) for i in ids)
    return np.array(ids),blocks,np.array(features)


def tally(values,blocks,n,cutoff=.5,inclusive=False):
    result=[]
    for count,pairs,offset in blocks:
        p=values[offset:offset+len(pairs)]
        edges=[(v,a,b) for v,(a,b) in zip(p,pairs,strict=True) if (v<=cutoff if inclusive else v<cutoff)]
        result.append(count-len(greedy(edges)))
    return np.array(result).reshape(-1,2**n)


def score(root):
    home=root.parent
    reference=json.loads((home/'approaching-caps/distance-lock.json').read_text())
    prior=np.load(home/'crowded-binding/layouts.npz')
    systems={};effects={};gates={};archives={}
    for s in (0,1):
        nets={}
        for arm in (*ARMS,'frozen'):
            path=(home/'crowded-binding/results'/f'{s}-context_future.pt' if arm=='frozen'
                  else root/'results'/f'{s}-{arm}.pt')
            net=model().eval()
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            nets[arm]=net
        for mode in ('outward','inward','retention'):
            old=mode=='retention';folder=home/'crowded-binding/replay' if old else root/'held'/mode
            rd=draws(4,16,410973 if old else 414973)
            for n in ([2] if old else [2,3]):
                ids,blocks,x=read_clips(folder,old,s,n)
                archives[mode+'_ids']=ids
                predictions={'distance':tally(variation(x),blocks,n,reference[str(s)]['threshold'],True)}
                for arm,net in nets.items():
                    predictions[arm]=tally(batch_scores(net,x),blocks,n)
                    if arm=='both_mixed':predictions['both_mixed_static']=tally(batch_scores(net,x,True),blocks,n)
                if old:np.testing.assert_array_equal(predictions['frozen'],prior[f'new_{s}_close_context_future'])
                worlds=np.array(list(product((0,1),repeat=n)))
                hits={};prefix=f'{mode}_{s}_{n}_'
                for arm,p in predictions.items():
                    k=prefix+arm;archives[k]=p
                    hit=p==n+worlds.sum(1);hits[arm]=hit.all(1).astype(float)
                    v=systems[k]=dict(direct=describe(hit.mean(1),rd),all_worlds=describe(hits[arm],rd))
                    for j,w in enumerate(worlds):
                        for shift in np.flatnonzero(w==0):
                            i=j+2**(n-shift-1)
                            v[f'unit_{j}_{i}']=describe(p[:,i]-p[:,j]==1,rd)
                    if not old and arm in ARMS:
                        gates[k]=v['direct'][0]>=.85 and v['all_worlds'][0]>=.75 and min(a[0] for k,a in v.items() if k.startswith('unit_'))>=.75
                for a,b in [('both_two','out_two'),('both_mixed','out_mixed'),('both_mixed','both_two'),('out_mixed','out_two')]:
                    key=prefix+a+'_minus_'+b
                    v=effects[key]=describe(hits[a]-hits[b],rd)
                    if mode=='inward' and (a,b) in [('both_two','out_two'),('both_mixed','out_mixed')]:
                        gates[key]=v[0]>=.20 and v[1]>0
                if old:
                    for a in ARMS:
                        key=prefix+a+'_minus_frozen'
                        effects[key]=describe(hits[a]-hits['frozen'],rd)
                        gates[key]=effects[key][0]>=-.05
    np.savez_compressed(root/'layouts.npz',**archives)
    (root/'summary.json').write_text(json.dumps(dict(systems=systems,effects=effects,gates=gates),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);score(p.parse_args().root)
