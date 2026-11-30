"""Test independent physical membership, crowd retention, and prior quantity skills."""
import argparse
from itertools import product
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.conditional_image_model import readers,read,features,head
from dense_motion.conditional_image_score import world_counts,physical_queries,measure,TRUTH
from dense_motion.five_cap_transfer import counts as lengths
from dense_motion.chain_length_score import draws,describe
from dense_motion.single_cue_fit import ARMS


def ambiguous_limits(b):
    rows=b['rows'];ids=b['ids'];index={v:i for i,v in enumerate(ids)}
    groups=np.full((64,2,8,4),-1);anchors=np.full(groups.shape,-2)
    for i,(ident,q,g,w,*_) in enumerate(rows):
        if g==3:groups[index[ident],q,w]=b['owner'][i];anchors[index[ident],q,w]=b['anchors'][i]
    assert (groups>=0).all()
    np.testing.assert_array_equal(anchors,np.broadcast_to(anchors[:,:,:1],anchors.shape))
    membership=groups[:,:,:,:,None]==groups[:,:,:,None,:]
    encoded=(membership*np.array([1,2,4,8])).sum(-1)
    # An identical query must get the same answer across the eight assignments.
    # Choosing its modal membership set bounds any deterministic predictor,
    # even one that is told all four true cap locations.
    best=np.max(np.stack([(encoded==answer).sum(2) for answer in range(16)]),axis=0)/8
    counts=np.array([w.bit_count()+1 for w in range(8)])
    return dict(query=float(best.mean()),count=float(np.bincount(counts).max()/8),joint=0.)


@torch.inference_mode()
def score(root,finished):
    home=root.parent;stats={};gates={};effects={};archive={};rd=draws(4,16,453193)
    for s in (0,1):
        hits={};mot,app=readers(home,s)
        modules={}
        for arm in (('start',*ARMS) if finished else ('start',)):
            f=home/'conditional-image/results'/f'{s}-image.pt' if arm=='start' else root/'results'/f'{s}-{arm}.pt'
            net=head().eval();net.load_state_dict(torch.load(f,weights_only=True,map_location='cpu'));modules[arm]=net
        for panel,code,folder in [('branch',453,root/'branches'),('crowd',454,root/'crowd/held'),('query',441,home/'departure-forecast/held'),('length',442,home/'five-cap-transfer/held')]:
            b=read(folder,s);ids=b['ids'];assert len(set(ids))==64 and np.all(ids//1000000==code)
            np.testing.assert_array_equal(ids,archive.setdefault(panel+'_ids',ids))
            if panel=='branch':limit=ambiguous_limits(b);stats[f'{s}_indistinguishable_upper_bounds']=limit
            x=features(b,mot,app)
            masks={'fixed':(x[:,:2]<0).all(1),'departure':b['y']==0}
            for arm,net in modules.items():masks[arm]=net(torch.from_numpy(x)).flatten().numpy()<0
            for arm,mask in masks.items():
                if panel in ('branch','query'):
                    n=4 if panel=='branch' else 5
                    exact,iou=physical_queries(b,mask,settings=n)
                    if panel=='branch':
                        p=world_counts(b,mask,{(q,g):8 for q,g in product((0,1),range(n))})
                    for q,g in product((0,1),range(n)):
                        k=f'{s}_{panel}_{q}_{g}_{arm}';v=exact[:,q,g]
                        hits[k]=v.all((1,2));archive[k]=v
                        stats[k]=dict(joint=describe(hits[k],rd),direct=describe(v.mean((1,2)),rd),iou=describe(iou[:,q,g].mean((1,2)),rd))
                        if panel=='branch':
                            pred=archive[k+'_count']=p[q,g];stats[k]['count']=describe((pred==TRUTH).mean(1),rd)
                            if g==3 and arm!='departure':
                                np.testing.assert_array_equal(pred,np.broadcast_to(pred[:,:1],pred.shape))
                                assert stats[k]['direct'][0]<=limit['query']+1e-9 and stats[k]['count'][0]<=limit['count']+1e-9
                        gates[k+'_direct']=bool(stats[k]['direct'][0]>=.85)
                else:
                    values=lengths(b,mask) if panel=='length' else world_counts(b,mask,{(g,n):2**n for g,n in product(range(3),(2,3))})
                    for pos,pred in values.items():
                        k=f'{s}_{panel}_'+'_'.join(map(str,pos))+'_'+arm
                        truth=(1 if panel=='length' else pos[1])+np.array([w.bit_count() for w in range(pred.shape[1])])
                        stats[k],gates[k],hits[k]=measure(pred,truth,rd);archive[k]=pred
            if panel in ('query','length'):
                # Compare unmodified fixed and starting-head results against the actual prior experiment.
                prior=np.load(home/'conditional-image/final-layouts.npz')
                for k in hits:
                    if f'_{panel}_' in k and k.endswith(('_start','_fixed')):
                        ref=k[:-5]+'image' if k.endswith('_start') else k
                        np.testing.assert_array_equal(archive[k],prior[ref])
        if finished:
            def mean(arm):
                return np.mean([hits[f'{s}_branch_{q}_{g}_{arm}'] for q,g in product((0,1),(1,2))],0)
            a,b=mean('isolated'),mean('redundant');k=f'{s}_single_gain';v=effects[k]=describe(a-b,rd)
            gates[k]=bool(v[0]>=.10 and v[1]>0 and a.mean()>=.75)
            for k,a in hits.items():
                if not k.endswith(('_isolated','_redundant')):continue
                for ref in ('fixed','start'):
                    kk=k+'_vs_'+ref;baseline=hits[k.rsplit('_',1)[0]+'_'+ref]
                    v=effects[kk]=describe(a.astype(float)-baseline,rd);gates[kk]=bool(v[0]>=-.05)
    name='final' if finished else 'baseline'
    np.savez_compressed(root/f'{name}-layouts.npz',**archive)
    (root/f'{name}.json').write_text(json.dumps(dict(systems=stats,gates=gates,effects=effects),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--finished',action='store_true');a=p.parse_args();score(a.root,a.finished)
