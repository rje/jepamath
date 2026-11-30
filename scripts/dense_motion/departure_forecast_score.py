"""Evaluate exactly which caps disappear after a query, with count and pixel controls."""
import argparse,json
from itertools import product
from pathlib import Path
import numpy as np
import torch
from dense_motion.chain_length_score import read,components,draws,describe,BindingModel,model,patch_scores,batch_scores


def model_votes(root,b,s,arm):
    turn=root.parent/'turn-nudge'
    path=turn/'start'/f'{s}-mixed.pt' if arm=='start' else turn/'results'/f'{s}-both.pt'
    w=torch.load(path,map_location='cpu',weights_only=True)
    mot=BindingModel('raw').eval();app=model().eval()
    mot.load_state_dict(w['motion']);app.load_state_dict(w['appearance'])
    return (batch_scores(mot,b['x'])<.5)&(patch_scores(app,b['patch'],'full')<.5)


def one_world(parts,anchors,owner,region_area,cap_overlap,event_overlap,cap_area,event_area):
    chosen=np.zeros((4,len(parts)),bool);found=anchors>=0
    chosen[found]=parts[None,:]==parts[anchors[found],None]
    truth=owner[:,None]==owner[None,:]
    predicted=chosen@cap_overlap>=.5*cap_area[None,:]
    correct=(predicted==truth).all(1)&found
    inter=np.diag(chosen@event_overlap)
    union=chosen@region_area+event_area-inter
    iou=inter/union
    return correct,iou,truth.sum(1)


def score(root,finished):
    rd=draws(4,16,441877);out={};gates={};archive={}
    for s in (0,1):
        b=read(root/'held',s);ids=b['ids'];assert len(set(ids))==64 and (ids//1000000==441).all()
        lookup={k:i for i,k in enumerate(ids)};archive['ids']=ids
        votes={'single':None,'all':None,'departure':b['y']==0,'start':model_votes(root,b,s,'start')}
        if finished:votes['both']=model_votes(root,b,s,'both')
        for arm,vote in votes.items():
            shape=(64,2,5,8);totals=np.full(shape,-1);exact=np.zeros((*shape,4),bool)
            iou=np.zeros((*shape,4));sizes=np.zeros((*shape,4),int);seen=np.zeros((*shape,4),bool)
            reg=pair=0
            for j,(ident,q,i,w,n,k,_) in enumerate(b['rows']):
                sl=slice(pair,pair+k);rs=slice(reg,reg+n);reg+=n;pair+=k
                if arm=='single':parts=np.arange(n)
                elif arm=='all':parts=np.zeros(n,int)
                else:_,parts=components(n,b['pair'][sl][vote[sl]])
                ix=lookup[ident],q,i,w
                assert totals[ix]<0
                totals[ix]=len(set(parts))
                seen[ix]=b['anchors'][j]>=0
                exact[ix],iou[ix],sizes[ix]=one_world(parts,b['anchors'][j],b['owner'][j],b['region_area'][rs],
                    b['cap_overlap'][rs],b['event_overlap'][rs],b['cap_area'][j],b['event_area'][j])
            assert pair==len(b['y']) and reg==len(b['region_area']) and (totals>=0).all() and np.all((iou>=0)&(iou<=1))
            archive[f'{s}_{arm}_answers']=exact;archive[f'{s}_{arm}_iou']=iou;archive[f'{s}_{arm}_totals']=totals
            truth=1+np.array([w.bit_count() for w in range(8)])
            for q,i in product((0,1),range(5)):
                key=f'{s}_{q}_{i}_{arm}';v=exact[:,q,i];d=iou[:,q,i];size=sizes[:,q,i]
                count_ok=totals[:,q,i]==truth;wrong_members=count_ok&~v.all(2)
                out[key]=result=dict(joint=describe(v.all((1,2)),rd),direct=describe(v.mean((1,2)),rd),
                    iou_pass=describe((d>=.75).mean((1,2)),rd),iou=describe(d.mean((1,2)),rd),
                    count_joint=describe(count_ok.all(1),rd),count_direct=describe(count_ok.mean(1),rd),
                    query_found=describe(seen[:,q,i].mean((1,2)),rd),count_correct=int(count_ok.sum()),
                    count_correct_wrong_members=int(wrong_members.sum()),by_size={})
                for group_size in range(1,5):
                    # Each rendered group assignment has the same number of queries per layout.
                    relevant=size==group_size;denom=relevant.sum((1,2))
                    result['by_size'][group_size]=describe((v&relevant).sum((1,2))/denom,rd)
                gates[key]=bool(result['joint'][0]>=.75 and result['direct'][0]>=.85 and result['iou_pass'][0]>=.85)
    name='final' if finished else 'baseline'
    (root/f'{name}.json').write_text(json.dumps(dict(systems=out,gates=gates),indent=2)+'\n')
    np.savez_compressed(root/f'{name}-layouts.npz',**archive)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--finished',action='store_true')
    a=p.parse_args();score(a.root,a.finished)
