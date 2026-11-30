"""Evaluate all joint assignments, a context ablation and retention of earlier lessons."""
import argparse,json
from itertools import product
from pathlib import Path
import numpy as np
import torch
from dense_motion.assembly_score import components
from dense_motion.camera_exposure_score import read_clips,tally,appearance_counts,read,patch_scores,batch_scores
from dense_motion.camera_exposure_fit import table,BindingModel,model
from dense_motion.common_motion_score import draws,describe,TOTALS


def skill_hits(home,s,mot,app):
    hits={}
    for reg,n in product(('outward','inward','opposed'),(2,3)):
        _,blocks,x=read_clips(home/'binding-curves/held'/reg,False,s,n,417)
        truth=n+np.array(list(product((0,1),repeat=n))).sum(1)
        hits[f'motion_{reg}_{n}']=(tally(batch_scores(mot,x),blocks,n)==truth).all(1)
    old=read(home/'connector-appearance/held',s)
    p,_=appearance_counts(old,patch_scores(app,old['x'],'full')<.5)
    hit=(p.reshape(64,2,3,4)==TOTALS).all(3)
    hits.update({f'appearance_{q}_{i}':hit[:,q,i] for q,i in product((0,1),range(3))})
    return hits


def layouts(bank,votes):
    ids=bank['ids'];assert len(set(ids))==64 and np.all(ids//1000000==436)
    ids_to_idx={v:i for i,v in enumerate(ids)}
    grouped={(q,t,n):np.full((64,2**(n-1)),-1) for q,t,n in product((0,1),(0,1),(3,4))}
    offset=0
    for ident,q,t,n,w,count,num,known in bank['rows']:
        sl=slice(offset,offset+num);edges=bank['pair'][sl][votes[sl]];offset+=num
        dst=grouped[q,t,n];i=ids_to_idx[ident];assert dst[i,w]<0
        dst[i,w]=components(count,edges)[0]
    assert offset==len(votes) and all((v>=0).all() for v in grouped.values())
    return grouped


def run(root,finished):
    rd=draws(4,16,436733);stats={};records={};gates={};effects={};retention={}
    for s in (0,1):
        bank=read(root/'held',s);records['ids']=bank['ids'];masks={'departure':bank['y']==0}
        cropped=bank['x'].copy();cropped[:,:,3,:]=0
        for arm in (('start','reference','mixed') if finished else ('start',)):
            mot=BindingModel('raw').eval();app=model().eval()
            args=dict(map_location='cpu',weights_only=True)
            if arm=='start':w={k:torch.load(root/'start'/f'{s}-{k}.pt',**args) for k in ('motion','appearance')}
            else:w=torch.load(root/'results'/f'{s}-{arm}.pt',**args)
            mot.load_state_dict(w['motion']);app.load_state_dict(w['appearance'])
            m=batch_scores(mot,bank['x'])<.5;a=patch_scores(app,bank['patch'],'full')<.5
            masks.update({arm:m&a,arm+'-motion':m,arm+'-appearance':a})
            if arm=='start':masks['masked']=(batch_scores(mot,cropped)<.5)&a
            if finished:
                hits=skill_hits(root.parent,s,mot,app)
                if arm=='start':prior=hits
                else:
                    for k,v in hits.items():retention[f'{s}_{arm}_{k}']=describe(v.astype(float)-prior[k],rd)
        for name,mask in masks.items():
            for (q,t,n),p in layouts(bank,mask).items():
                bits=np.array(list(product((0,1),repeat=n-1)));truth=1+bits.sum(1);hit=p==truth
                key=f'{s}_{q}_{t}_{n}_{name}';records[key]=p
                units=[describe(p[:,i+(1<<(n-2-j))]-p[:,i]==1,rd) for i,w in enumerate(bits) for j in np.flatnonzero(w==0)]
                stats[key]=dict(joint=describe(hit.all(1),rd),direct=describe(hit.mean(1),rd),units=units,
                                full_count=describe(hit[:,-1],rd))
                gates[key]=bool(stats[key]['joint'][0]>=.75 and stats[key]['direct'][0]>=.85 and min(x[0] for x in units)>=.75)
        if finished:
            gain=[]
            for q,t,n in product((0,1),(0,1),(3,4)):
                key=f'{s}_{q}_{t}_{n}_';truth=1+np.array(list(product((0,1),repeat=n-1))).sum(1)
                def correct(arm):return (records[key+arm]==truth).all(1).astype(float)
                d=correct('mixed')-correct('reference');effects[key+'gain']=describe(d,rd)
                vs=effects[key+'vs_start']=describe(correct('mixed')-correct('start'),rd)
                if n==4:gain.append(d)
                else:gates[key+'retained']=bool(vs[0]>=-.05)
            effect=effects[f'{s}_four_gain']=describe(np.mean(gain,axis=0),rd)
            gates[f'{s}_four_gain']=bool(effect[0]>=.15 and effect[1]>0)
    prefix='final' if finished else 'baseline'
    np.savez_compressed(root/f'{prefix}-layouts.npz',**records)
    (root/f'{prefix}.json').write_text(json.dumps(dict(systems=stats,effects=effects,gates=gates,retention=retention),indent=2)+'\n')


def qualify(root):
    audit={}
    for s in (0,1):
        data=read(root/'upload',s);assert len(set(data['ids']))==192 and np.all(data['ids']//1000000==435)
        index,counts=table(data)
        n=len(data['key']);per_len=[]
        for axis in (0,1):
            keep=data['key'][:,1]==axis
            per_len.append(dict(total=int(keep.sum()),known=int(np.isfinite(data['y'][keep]).sum())))
        coverage={(row[0],row[5],int(y)) for row,y in zip(data['key'],data['y'],strict=True) if np.isfinite(y)}
        audit[s]=dict(total=n,pools_total=len(coverage),matched_pools=len(index),eligible_rows=counts.sum(0).tolist(),per_length=per_len)
        assert len(index)>0 and (counts>0).all()
        selected=index[:,:,0].flatten()
        assert set(data['key'][selected,0])==set(data['ids']) and set(data['y'][selected])=={0.,1.}
    (root/'coverage.json').write_text(json.dumps(audit,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--finished',action='store_true');p.add_argument('--qualify',action='store_true')
    a=p.parse_args()
    if a.qualify:qualify(a.root)
    else:run(a.root,a.finished)
