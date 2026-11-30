"""Compare counts across shape-matched four-cap graphs on held layouts."""
import argparse,json
from itertools import product
from pathlib import Path
import numpy as np
import torch
from dense_motion.chain_length_score import read,patch_scores,batch_scores,BindingModel,model,components,draws,describe,measure
from dense_motion.branching_assemblies import GRAPHS


def grouped(bank,votes,panel=437,*,partial=False):
    ids=bank['ids'];assert len(set(ids))==64 and (ids//1000000==panel).all()
    index={v:i for i,v in enumerate(ids)}
    data=np.full((64,2,2,3,8),-1);offset=0
    for ident,q,t,g,w,n,k,known in bank['rows']:
        sel=slice(offset,offset+k);offset+=k
        assert data[index[ident],q,t,g,w]==-1
        data[index[ident],q,t,g,w]=components(n,bank['pair'][sel][votes[sel]])[0]
    assert offset==len(votes)
    if panel==438 or partial:assert (data[:,:,1]>=0).all() and (data[:,:,0]==-1).all()
    else:assert (data>=0).all()
    return data


def run(root,finished,expansion=False):
    panel=438 if expansion else 437
    rd=draws(4,16,panel*1000+363);truth=1+np.array(list(product((0,1),repeat=3))).sum(1)
    records={};stats={};gates={};effects={};source=root.parent/'chain-length'
    for s in (0,1):
        bank=read(root/'held',s);records['ids']=bank['ids'];masks={'departure':bank['y']==0}
        for arm in (('start','reference','mixed') if finished else ('start',)):
            kwargs=dict(weights_only=True,map_location='cpu')
            if arm=='start':w={k:torch.load(source/'start'/f'{s}-{k}.pt',**kwargs) for k in ('motion','appearance')}
            else:w=torch.load(source/'results'/f'{s}-{arm}.pt',**kwargs)
            mot=BindingModel('raw').eval();app=model().eval();mot.load_state_dict(w['motion']);app.load_state_dict(w['appearance'])
            a=patch_scores(app,bank['patch'],'full')<.5;m=batch_scores(mot,bank['x'])<.5
            masks[arm]=a&m
            masks[arm+'-motion']=m;masks[arm+'-appearance']=a
            if arm=='start':
                x=bank['x'].copy();x[:,:,3]=0
                masks['masked']=a&(batch_scores(mot,x)<.5)
        for arm,vote in masks.items():
            data=grouped(bank,vote,panel)
            if expansion:
                for q,g in product((0,1),range(3)):
                    mode=('reference','weak','matched')[g];key=f'{s}_{q}_{mode}_{arm}'
                    p=records[key]=data[:,q,1,g].copy()
                    stats[key],_=measure(p,4,rd)
                    hit=p[:,1:]==truth[1:];v=stats[key]
                    v['multi_joint']=describe(hit.all(1),rd);v['multi_direct']=describe(hit.mean(1),rd)
                    v['multi_units']=v['units'][3:]
                    v['by_assignment']=[describe(p[:,w]==truth[w],rd) for w in range(8)]
                    d=hit.all(1).astype(float)-(data[:,q,1,0,1:]==truth[1:]).all(1)
                    effects[key]=describe(d,rd)
                    gates[key]=bool(v['multi_joint'][0]>=.75 and v['multi_direct'][0]>=.85 and
                                    min(u[0] for u in v['multi_units'])>=.75 and d.mean()>=-.05)
                continue
            for q,t,g in product((0,1),(0,1),range(3)):
                key=f'{s}_{q}_{t}_{GRAPHS[g]}_{arm}';p=records[key]=data[:,q,t,g]
                stats[key],gates[key]=measure(p,4,rd)
                if g:
                    d=(p==truth).all(1).astype(float)-(data[:,q,t,0]==truth).all(1)
                    effects[key]=describe(d,rd)
                    if arm=='mixed':gates[key+'_retained']=bool(d.mean()>=-.05)
    tag='final' if finished else 'baseline'
    np.savez_compressed(root/f'{tag}-layouts.npz',**records)
    (root/f'{tag}.json').write_text(json.dumps(dict(systems=stats,effects=effects,gates=gates),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--finished',action='store_true')
    p.add_argument('--expansion',action='store_true');a=p.parse_args();run(a.root,a.finished,a.expansion)
