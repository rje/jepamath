"""Score temporal grouping on independent physical removals, hidden stocks and archived skills."""
from pathlib import Path
from itertools import product
import argparse
import json
import numpy as np
import torch
from dense_motion.temporal_connection_fit import ARMS,arm_input,tensors,reader,read
from dense_motion.conditional_image_score import world_counts,physical_queries,TRUTH
from dense_motion.five_cap_transfer import counts as length_counts
from dense_motion.single_cue_score import ambiguous_limits
from dense_motion.covered_memory_score import draws,describe,score as memory_score
from dense_motion.mixed_paint_lesson_score import PAINTS
from dense_motion.covered_assemblies import components


@torch.inference_mode()
def decisions(root,b,s,finished,short=False):
    x,base=tensors(b)
    out={'fixed':base.numpy()<0}
    valid=b['available'];prob=torch.from_numpy(4*b['features'][:,:,0]).sigmoid().numpy()
    avg=(prob*valid).sum(1)/valid.sum(1)
    out['average']=(b['motion']<.5)&(avg<.5)
    if 'y' in b:out['removal']=b['y']==0
    if finished:
        for arm,step in product(ARMS,(2000,8000) if short else (8000,)):
            net=reader().eval();net.load_state_dict(torch.load(root/'results'/f'{s}-{arm}-{step}.pt',weights_only=True,map_location='cpu'))
            out[f'{arm}-{step}']=(base+net(arm_input(x,arm)).flatten()).numpy()<0
            if arm=='temporal' and step==8000 and 'features' in b:
                out['temporal-initial']=(base+net(arm_input(x,'static')).flatten()).numpy()<0
                order=[0,4,3,2,1]
                # Each later observation and its availability keep their correspondence.
                rev,check=tensors(dict(motion=b['motion'],features=b['features'][:,order],available=b['available'][:,order]))
                torch.testing.assert_close(check,base)
                out['temporal-reordered']=(base+net(rev).flatten()).numpy()<0
    return out


def branches(root,finished):
    rd=draws(4,16,464138);stats={};effects={};gates={};archive={}
    for s in (0,1):
        b=read(root/'branches',s);ids=b['ids'];assert len(set(ids))==64 and (ids//1000000==464).all()
        np.testing.assert_array_equal(archive.setdefault('ids',ids),ids)
        limits=ambiguous_limits(b);stats['uninformative_limits']=limits
        for a,v in decisions(root,b,s,finished,short=True).items():
            hits,iou=physical_queries(b,v,settings=4)
            counts=world_counts(b,v,{(q,g):8 for q,g in product((0,1),range(4))})
            for q,g in product((0,1),range(4)):
                k=f'{s}_{q}_{g}_{a}';answer=hits[:,q,g];joint=answer.all((1,2));pred=counts[q,g]
                archive[k]=joint;archive[k+'_counts']=pred
                stats[k]=dict(complete=describe(joint,rd),direct=describe(answer.mean((1,2)),rd),iou=describe(iou[:,q,g].mean((1,2)),rd),counts=describe((pred==TRUTH).mean(1),rd))
                if g==3 and a!='removal':
                    np.testing.assert_array_equal(pred,np.broadcast_to(pred[:,:1],pred.shape))
                    assert stats[k]['direct'][0]<=limits['query']+1e-9 and stats[k]['counts'][0]<=limits['count']+1e-9
                if g<3:gates[k]=bool(stats[k]['direct'][0]>=.85)
            mean=np.mean([archive[f'{s}_{q}_{g}_{a}'] for q,g in product((0,1),range(3))],axis=0)
            archive[f'{s}_{a}_mean']=mean;stats[f'{s}_{a}_mean']=describe(mean,rd)
        if finished:
            diff=archive[f'{s}_temporal-8000_mean']-archive[f'{s}_static-8000_mean']
            gain=effects[f'{s}_gain']=describe(diff,rd)
            gates[f'{s}_primary']=bool(gain[0]>=.10 and gain[1]>0 and stats[f'{s}_temporal-8000_mean'][0]>=.75)
    tag='final' if finished else 'baseline';np.savez_compressed(root/f'branch-{tag}-layouts.npz',**archive)
    (root/f'branch-{tag}.json').write_text(json.dumps(dict(systems=stats,effects=effects,gates=gates),indent=2)+'\n')


def stocks(root,finished):
    dest=root/'stocks';dest.mkdir(exist_ok=True);data={};stats={}
    for s in (0,1):
        b=read(root/'stock-features',s);ids=b['ids'];assert len(set(ids))==64 and (ids//1000000==465).all();index={v:i for i,v in enumerate(ids)}
        for arm,v in decisions(root,b,s,finished).items():
            pred=np.full((64,4,8),-1);loc=np.zeros((64,4,8,2));native=np.full_like(pred,-1);off=0
            for j,(ident,p,o,n,k) in enumerate(b['rows']):
                sl=slice(off,off+k);off+=k;i=index[ident];assert pred[i,p,o]<0
                pred[i,p,o]=components(n,b['pair'][sl][v[sl]])[0];loc[i,p,o]=b['xy'][j];native[i,p,o]=n
            assert off==len(v) and (pred>=0).all()
            data[s,arm]=(pred,loc,native)
    for arm in [a for s,a in data if s==0]:
        for p,name in enumerate(PAINTS):
            folder=dest/f'{name}-{arm}';folder.mkdir(exist_ok=True)
            for c in range(4):
                sl=slice(c*16,(c+1)*16)
                vals=[np.stack([data[s,arm][i][sl,p] for s in (0,1)],axis=1) for i in range(3)]
                np.savez_compressed(folder/f'cell-{c}.npz',ids=ids[sl],counts=vals[0],locations=vals[1],native=vals[2])
            memory_score(folder,465,root.parent)
            stats[name+'_'+arm]=json.loads((folder/'summary.json').read_text())
    tag='final' if finished else 'baseline';(root/f'stock-{tag}.json').write_text(json.dumps(stats,indent=2)+'\n')


def legacy(root,family,finished):
    ref=np.load(root.parent/'painted-appearance/retention-layouts.npz');rd=draws(4,16,441363);stats={};gates={};effects={}
    for s in (0,1):
        b=read(root/family,s)
        for arm,v in decisions(root,b,s,finished).items():
            if family=='query':
                ans,_=physical_queries(b,v);cases={(q,g):ans[:,q,g].all((1,2)) for q,g in product((0,1),range(5))}
            else:
                cases={}
                for key,p in length_counts(b,v).items():
                    truth=1+np.array([w.bit_count() for w in range(p.shape[1])]);cases[key]=(p==truth).all(1)
            for case,hit in cases.items():
                k='_'.join(map(str,(s,family,*case)));stem=k+'_'+arm
                if arm=='fixed':np.testing.assert_array_equal(hit,ref[k+'_varied-8000'])
                stats[stem]=describe(hit,rd)
                for r in ('start','varied-8000'):
                    key=stem+'_vs_'+r;eff=effects[key]=describe(hit.astype(float)-ref[k+'_'+r],rd)
                    gates[key]=bool(eff[0]>=-.05)
    tag='final' if finished else 'baseline'
    (root/f'{family}-{tag}.json').write_text(json.dumps(dict(systems=stats,effects=effects,gates=gates),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('kind',choices=('branch','stock','query','length'));p.add_argument('--finished',action='store_true');a=p.parse_args()
    if a.kind=='branch':branches(a.root,a.finished)
    elif a.kind=='stock':stocks(a.root,a.finished)
    else:legacy(a.root,a.kind,a.finished)
