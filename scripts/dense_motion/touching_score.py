"""Test each available source of evidence and a frozen equal-logit combination."""
import argparse
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.special import logit
import torch
from dense_motion.common_motion_score import TOTALS,draws,describe
from dense_motion.assembly_score import components,models
from dense_motion.direction_curriculum_score import batch_scores
from dense_motion.crowded_binding_data import candidates
from dense_motion.rigid_distance import variation
from dense_motion.appearance_lesson_score import scores as patch_scores
from dense_motion.appearance_lesson_fit import ARMS,model


def score(root,motion=False,appearance=False,viewpoint=False,agreement=False):
    home=next(d for d in root.resolve().parents if (d/'common-motion').is_dir())
    gap_cut=json.loads((home/'common-motion/initial-results.json').read_text())['training']
    dist_cut=json.loads((home/'approaching-caps/distance-lock.json').read_text())
    base=427 if viewpoint else 426
    records={};systems={};gates={};effects={};rd=draws(4,16,base*1000+811)
    for s in (0,1):
        nets=models(home,s,True,lesson=motion)
        patches={}
        if appearance:
            for arm in ARMS:
                net=patches[arm]=model().eval()
                net.load_state_dict(torch.load(home/'connector-appearance/results'/f'{s}-{arm}.pt',map_location='cpu',weights_only=True))
        for q,t,m in product((0,1),repeat=3):
            if viewpoint and (t,m) not in ((0,1),(1,0)):continue
            xs=[];images=[];blocks=[];gap=[];targets=[];ids=[]
            for c in range(4):
                with np.load(root/f'cell-{c}.npz') as z:
                    ids.extend(z['ids'])
                    for rank in range(16):
                        k=f'{rank}_{q}_{t}_{m}_{s}'
                        movies=z[k];events=z['gone_'+k]
                        for w,clip in enumerate(movies):
                            n,pairs,x=candidates(clip,16)
                            blocks.append((n,pairs,len(xs)))
                            xs.extend(x);images.extend(z[f'patch_{k}_{w}']);gap.extend(z[f'gap_{k}_{w}'])
                            for a,b in pairs:
                                e=events[w]
                                targets.append(e[a].sum()==e[b].sum()==1 and e[a].argmax()==e[b].argmax())
            assert len(set(ids))==64 and np.all(np.array(ids)//1000000==base)
            records['ids']=ids;xs=np.array(xs);images=np.array(images);gap=np.array(gap)
            bound={'departure':np.array(targets),'distance':variation(xs)<=dist_cut[str(s)]['threshold'],
                   'gap':gap[:,0]>gap_cut[str(s)]['cut']}
            probs={a:batch_scores(net,xs) for a,net in nets.items()}
            probs.update({'patch_'+a:patch_scores(net,images,a) for a,net in patches.items()})
            if motion and appearance:
                a,b=(np.clip(probs[k],1.e-7,1-1.e-7) for k in ('observed','patch_full'))
                probs['fused']=(logit(a)+logit(b))/2
            bound.update({name:pred<(0 if name=='fused' else .5) for name,pred in probs.items()})
            if agreement:
                bound['both_bound']=bound['observed']&bound['patch_full']
            for name,join in bound.items():
                counts=[components(n,[edge for edge,use in zip(pairs,join[start:start+len(pairs)],strict=True) if use])[0]
                        for n,pairs,start in blocks]
                pred=np.array(counts).reshape(64,4)
                k=f'{s}_{q}_{t}_{m}_{name}';records[k]=pred;ok=pred==TOTALS
                changes=[describe(pred[:,j]-pred[:,i]==1,rd) for i,j in ((0,1),(0,2),(1,3),(2,3))]
                v=systems[k]=dict(all_worlds=describe(ok.all(1),rd),direct=describe(ok.mean(1),rd),unit=changes)
                if t and m and name!='departure':
                    np.testing.assert_array_equal(pred,np.broadcast_to(pred[:,:1],pred.shape))
                    assert v['all_worlds'][0]==0 and v['direct'][0]<=.5
                else:
                    gates[k]=bool(v['all_worlds'][0]>=.75 and v['direct'][0]>=.85 and all(c[0]>=.75 for c in changes))
        if motion and appearance:
            for q in (0,1):
                for t,m,specialist in [(0,1,'patch_full'),(1,0,'observed')]:
                    prefix=f'{s}_{q}_{t}_{m}_'
                    d=(records[prefix+'fused']==TOTALS).all(1).astype(float)-(records[prefix+specialist]==TOTALS).all(1)
                    k=prefix+'keep_'+specialist;effects[k]=describe(d,rd);gates[k]=bool(effects[k][0]>=-.05)
        # Average all-four scores over the two cue-specific conditions and the two sizes within layout.
        if motion and appearance:
            for name in ('observed','patch_full'):
                d=np.mean([(records[f'{s}_{q}_{t}_{m}_fused']==TOTALS).all(1).astype(float)
                          -(records[f'{s}_{q}_{t}_{m}_{name}']==TOTALS).all(1)
                          for q in (0,1) for t,m in [(0,1),(1,0)]],axis=0)
                k=f'{s}_fused_over_{name}';effects[k]=describe(d,rd);gates[k]=bool(effects[k][0]>=.1 and effects[k][1]>0)
    tag='combined' if motion and appearance else 'motion' if motion else 'appearance' if appearance else 'controls'
    if agreement:
        tag='agreement'
        for s,q in product((0,1),repeat=2):
            for t,m,specialist in [(0,1,'patch_full'),(1,0,'observed')]:
                prefix=f'{s}_{q}_{t}_{m}_'
                a=(records[prefix+'both_bound']==TOTALS).all(1)
                b=(records[prefix+specialist]==TOTALS).all(1)
                k=prefix+'both_bound_keep_'+specialist;effects[k]=describe(a.astype(float)-b,rd);gates[k]=bool(effects[k][0]>=-.05)
            for name in ('observed','patch_full','fused'):
                delta=np.mean([(records[f'{s}_{q}_{t}_{m}_both_bound']==TOTALS).all(1).astype(float)
                               -(records[f'{s}_{q}_{t}_{m}_{name}']==TOTALS).all(1) for t,m in ((0,1),(1,0))],axis=0)
                k=f'{s}_{q}_both_bound_over_{name}';effects[k]=describe(delta,rd)
                if name!='fused':gates[k]=bool(effects[k][0]>=.1 and effects[k][1]>0)
    np.savez_compressed(root/f'{tag}-layouts.npz',**records)
    (root/f'{tag}-results.json').write_text(json.dumps(dict(systems=systems,effects=effects,gates=gates),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--motion',action='store_true');p.add_argument('--appearance',action='store_true')
    p.add_argument('--viewpoint',action='store_true')
    p.add_argument('--agreement',action='store_true')
    a=p.parse_args();score(a.root,a.motion,a.appearance,a.viewpoint,a.agreement)
