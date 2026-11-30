"""Score a passive motion architecture against equal-time learning and fixed old readers."""
import argparse,json
from itertools import product
from pathlib import Path
import numpy as np
import torch
from dense_motion.rigid_reference_fit import network
from dense_motion.chain_length_score import read,components,measure,draws,describe,layouts,skill_hits,model,patch_scores,batch_scores
from dense_motion.five_cap_transfer import counts as long_counts
from dense_motion.branching_score import grouped
from dense_motion.turn_nudge_score import TRUTH


def pack_counts(bank,mask):
    ids=bank['ids'];assert len(set(ids))==64 and (ids//1000000==443).all()
    idx={v:i for i,v in enumerate(ids)};data=np.full((64,2,4,8),-1);pos=0
    for ident,q,g,w,n,num,_ in bank['rows']:
        sl=slice(pos,pos+num);pos+=num
        assert data[idx[ident],q,g,w]<0
        data[idx[ident],q,g,w]=components(n,bank['pair'][sl][mask[sl]])[0]
    assert pos==len(mask) and (data>=0).all()
    return data


def predict(b,net,app):
    return (batch_scores(net,b['x'])<.5)&(patch_scores(app,b['patch'],'full')<.5)


def familiar(home,s,net,app):
    hits={k:v for k,v in skill_hits(home,s,net,app).items() if k.startswith('motion_')}
    chain=read(home/'chain-length/held',s)
    for (q,t,n),p in layouts(chain,predict(chain,net,app)).items():
        truth=1+np.array(list(product((0,1),repeat=n-1))).sum(1)
        hits[f'436_{q}_{t}_{n}']=(p==truth).all(1)
    prior=json.loads((home/'turn-nudge/final.json').read_text())['gates']
    for kind in ('graphs','expansion'):
        exp=kind=='expansion';bank=read(home/'turn-nudge'/kind,s)
        data=grouped(bank,predict(bank,net,app),440,partial=exp);sl=slice(1,None) if exp else slice(None)
        for q,t,g in product((0,1),((1,) if exp else (0,1)),range(3)):
            k=f'{s}_{kind}_{q}_{t}_{g}_both_transfer'
            if prior[k]:hits['440_'+k]=(data[:,q,t,g,sl]==TRUTH[sl]).all(1)
    return hits


def score(root,finished):
    home=root.parent;rd=draws(4,16,443439);records={};stats={};gates={};effects={};ret={}
    for s in (0,1):
        f=home/'turn-nudge/results'/f'{s}-both.pt'
        w=torch.load(f,map_location='cpu',weights_only=True);app=model().eval();app.load_state_dict(w['appearance'])
        b=read(root/'held',s);long=read(home/'five-cap-transfer/held',s);appearance=patch_scores(app,b['patch'],'full')<.5
        records['ids']=b['ids'];records['five_ids']=long['ids']
        masks={'departure':b['y']==0,'ideal_motion':(b['y']==0)&appearance}
        for arm in (('start','unfitted','ordinary','centered') if finished else ('start','unfitted')):
            net=network('ordinary' if arm in ('start','ordinary') else 'centered',w['motion']).eval()
            if arm in ('ordinary','centered'):
                net.load_state_dict(torch.load(root/'results'/f'{s}-{arm}.pt',weights_only=True,map_location='cpu'))
            masks[arm]=(batch_scores(net,b['x'])<.5)&appearance
            lv=long_counts(long,predict(long,net,app))
            for (q,t,n),p in lv.items():
                k=f'{s}_long_{q}_{t}_{n}_{arm}';records[k]=p;stats[k],gates[k]=measure(p,n,rd)
            if finished and arm!='unfitted':
                hits=familiar(home,s,net,app)
                if arm=='start':before=hits
                else:
                    for k,v in hits.items():ret[f'{s}_{arm}_{k}']=describe(v.astype(float)-before[k],rd)
        for arm,vote in masks.items():
            data=pack_counts(b,vote)
            for q,g in product((0,1),range(4)):
                k=f'{s}_{q}_{g}_{arm}';p=records[k]=data[:,q,g].copy()
                v,gate=measure(p,4,rd);exp=g>=2;sl=slice(1,None) if exp else slice(None)
                ok=p[:,sl]==TRUTH[sl];v['scored_joint']=describe(ok.all(1),rd);v['scored_direct']=describe(ok.mean(1),rd)
                stats[k]=v;gates[k]=bool(v['scored_joint'][0]>=.75 and v['scored_direct'][0]>=.85 and min(x[0] for x in (v['units'][3:] if exp else v['units']))>=.75)
        if finished:
            diff=[]
            for q,g in product((0,1),range(4)):
                sl=slice(1,None) if g>=2 else slice(None)
                def hits(arm):return (records[f'{s}_{q}_{g}_{arm}'][:,sl]==TRUTH[sl]).all(1).astype(float)
                d=hits('centered')-hits('ordinary');effects[f'{s}_{q}_{g}']=describe(d,rd)
                if q==0:diff.append(d)
            v=effects[f'{s}_small_gain']=describe(np.mean(diff,axis=0),rd)
            gates[f'{s}_small_gain']=bool(v[0]>=.10 and v[1]>0)
    tag='final' if finished else 'baseline'
    np.savez_compressed(root/f'{tag}-layouts.npz',**records)
    (root/f'{tag}.json').write_text(json.dumps(dict(systems=stats,gates=gates,effects=effects,retention=ret),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--finished',action='store_true')
    a=p.parse_args();score(a.root,a.finished)
