"""Fixed threshold and learned motion readers on paired active and common-motion worlds."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from dense_motion.assembly_score import components,models
from dense_motion.crowded_binding_data import candidates
from dense_motion.rigid_distance import variation
from dense_motion.direction_curriculum_score import batch_scores,draws,describe

TOTALS=np.array([1,2,2,3])


def calibrate(root,s):
    data=[np.load(root/f'train-{c}-{s}.npz') for c in range(4)]
    x=np.concatenate([d['features'][:,0] for d in data])
    y=np.concatenate([d['y'] for d in data])
    valid=np.isfinite(y);x=x[valid];bound=y[valid]==0
    cut=np.r_[-np.inf,np.unique(x)]
    pred=x[:,None]>cut[None,:]
    acc=.5*(pred[bound].mean(0)+(~pred[~bound]).mean(0))
    index=int(acc.argmax())
    return float(cut[index]),float(acc[index])


def score(root,lesson=False):
    home=root.parent
    reference=json.loads((home/'approaching-caps/distance-lock.json').read_text())
    out={};records={};diff={};checks={};gates={};training={}
    rd=draws(4,16,424685)
    for s in (0,1):
        cut,bal=calibrate(root,s);training[s]=dict(cut=cut,balanced_accuracy=bal)
        nets=models(home,s,True,lesson=lesson)
        for q in (0,1):
            for mode in (0,1):
                blocks=[];x=[];gap=[];gone=[];ids=[]
                for c in range(4):
                    z=np.load(root/f'cell-{c}.npz')
                    ids.extend(z['ids'])
                    for rank in range(16):
                        key=f'{rank}_{q}_{mode}_{s}'
                        for w,clip in enumerate(z[key]):
                            n,pairs,features=candidates(clip,16)
                            physical=z['physical_'+key][w];events=z['gone_'+key][w]
                            distances=cdist(clip[0,:n],physical)
                            ai,bi=linear_sum_assignment(distances)
                            known={int(a):int(b) for a,b in zip(ai,bi,strict=True) if distances[a,b]<=4}
                            owner=[0,w//2,w//2+w%2]
                            blocks.append((n,pairs,len(x),known,owner))
                            gap.extend(z[f'gap_{key}_{w}'])
                            x.extend(features)
                            for a,b in pairs:
                                both=events[a].sum()==events[b].sum()==1
                                gone.append(both and events[a].argmax()==events[b].argmax())
                assert len(set(ids))==64 and all(i//1000000==424 for i in ids)
                if 'ids' in records:np.testing.assert_array_equal(records['ids'],ids)
                records['ids']=ids
                x=np.asarray(x);value,blocked=np.array(gap).T
                motion=variation(x)<=reference[str(s)]['threshold'];seen=value>cut
                systems={'gap':seen,'visible_gap':seen&~blocked.astype(bool),'distance':motion,
                         'visible_distance':motion&~blocked.astype(bool),'departure':np.array(gone)}
                systems.update({name:batch_scores(net,x)<.5 for name,net in nets.items()})
                checks[f'{s}_{q}_{mode}']=dict(candidate_pairs=len(x),blocked=int(blocked.sum()),
                    native_starts=describe(np.array([n==len(k)==3 for n,_,_,k,_ in blocks]).reshape(64,4).mean(1),rd))
                for name,join in systems.items():
                    pred=[];errors=[]
                    for n,pairs,start,known,owner in blocks:
                        edges=[e for e,v in zip(pairs,join[start:start+len(pairs)],strict=True) if v]
                        count,parts=components(n,edges);pred.append(count)
                        cross=any(owner[known[a]]!=owner[known[b]] for a,b in edges if a in known and b in known)
                        split=(n!=len(known) or len(known)!=3 or any(owner[known[a]]==owner[known[b]] and parts[a]!=parts[b] for a in known for b in known))
                        errors.append((cross,split))
                    k=f'{s}_{q}_{mode}_{name}';p=records[k]=np.array(pred).reshape(64,4);hit=p==TOTALS
                    e=np.array(errors).reshape(64,4,2)
                    out[k]=dict(all_worlds=describe(hit.all(1),rd),direct=describe(hit.mean(1),rd),
                                false_bridge=describe(e[:,:,0].mean(1),rd),split_or_unmapped=describe(e[:,:,1].mean(1),rd))
                    gates[k]=bool(out[k]['all_worlds'][0]>=.75 and out[k]['direct'][0]>=.85)
                    if mode:
                        active=records[f'{s}_{q}_0_{name}']==TOTALS
                        d=active.all(1).astype(float)-hit.all(1)
                        diff[f'{s}_{q}_{name}']=dict(joint=describe(d,rd),direct=describe((active.astype(float)-hit).mean(1),rd))
                        if name in ('gap','visible_gap','departure'):
                            np.testing.assert_array_equal(records[f'{s}_{q}_0_{name}'],p)
    tag='lesson' if lesson else 'initial'
    np.savez_compressed(root/f'{tag}-layouts.npz',**records)
    (root/f'{tag}-results.json').write_text(json.dumps(dict(systems=out,effects=diff,gates=gates,training=training,coverage=checks),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--lesson',action='store_true')
    a=p.parse_args();score(a.root,a.lesson)
