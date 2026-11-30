"""Independently test unseen degree-three parts and matched outer movement after a factorial lesson."""
import argparse,json
from itertools import product
from pathlib import Path
import numpy as np
import torch
from dense_motion.turn_nudge_fit import ARMS,BindingModel,model,table,read
from dense_motion.branching_score import grouped,GRAPHS,patch_scores,batch_scores
from dense_motion.chain_length_score import layouts,measure,draws,describe,skill_hits

TRUTH=1+np.array(list(product((0,1),repeat=3))).sum(1)


def join(bank,mot,app):
    return (batch_scores(mot,bank['x'])<.5)&(patch_scores(app,bank['patch'],'full')<.5)


def run(root,finished):
    records={};stats={};effects={};gates={};ret={};rd=draws(4,16,440913)
    for s in (0,1):
        banks={p:read(root/p,s) for p in ('graphs','expansion')}
        assert set(banks['graphs']['ids']).isdisjoint(banks['expansion']['ids'])
        for kind,b in banks.items():records[kind+'_ids']=b['ids']
        prior_hits={}
        for arm in (('departure','start',*ARMS) if finished else ('departure','start')):
            if arm!='departure':
                folder='start' if arm=='start' else 'results';name='mixed' if arm=='start' else arm
                w=torch.load(root/folder/f'{s}-{name}.pt',map_location='cpu',weights_only=True)
                mot=BindingModel('raw').eval();app=model().eval();mot.load_state_dict(w['motion']);app.load_state_dict(w['appearance'])
                if finished and arm in ('start','both'):
                    hits=skill_hits(root.parent,s,mot,app)
                    cb=read(root.parent/'chain-length/held',s)
                    for (q,t,n),p in layouts(cb,join(cb,mot,app)).items():
                        truth=1+np.array(list(product((0,1),repeat=n-1))).sum(1)
                        hits[f'chain_{q}_{t}_{n}']=(p==truth).all(1)
                    if arm=='start':prior_hits=hits
                    else:ret.update({f'{s}_{k}':describe(v.astype(float)-prior_hits[k],rd) for k,v in hits.items()})
            for kind,b in banks.items():
                exp=kind=='expansion';vote=b['y']==0 if arm=='departure' else join(b,mot,app)
                data=grouped(b,vote,440,partial=exp)
                for q,t,g in product((0,1),((1,) if exp else (0,1)),range(3)):
                    k=f'{s}_{kind}_{q}_{t}_{g}_{arm}';p=records[k]=data[:,q,t,g].copy()
                    val,ab=measure(p,4,rd);stats[k]=val;gates[k+'_absolute']=ab
                    sl=slice(1,None) if exp else slice(None);y=TRUTH[sl]
                    hit=p[:,sl]==y;delta=hit.all(1).astype(float)-(data[:,q,t,0,sl]==y).all(1)
                    effects[k+'_retention']=describe(delta,rd)
                    if exp:
                        val['multi_joint']=describe(hit.all(1),rd);val['multi_direct']=describe(hit.mean(1),rd)
                        ab=val['multi_joint'][0]>=.75 and val['multi_direct'][0]>=.85 and min(v[0] for v in val['units'][3:])>=.75
                        gates[k+'_absolute']=bool(ab)
                    gates[k+'_transfer']=bool(ab and delta.mean()>=-.05)
        if finished:
            for kind,subset,other in [('graphs',[(0,0),(0,1)],'weak'),('expansion',[(0,1),(1,1)],'turn')]:
                def difference(left,right):
                    vals=[]
                    for q,t in subset:
                        k=f'{s}_{kind}_{q}_{t}_2_';sl=slice(1,None) if kind=='expansion' else slice(None)
                        a=(records[k+left][:,sl]==TRUTH[sl]).all(1)
                        b=(records[k+right][:,sl]==TRUTH[sl]).all(1)
                        vals.append(a.astype(float)-b)
                    return describe(np.mean(vals,axis=0),rd)
                for a,b in [('both',other),('turn','baseline'),('weak','baseline'),('both','baseline')]:
                    effects[f'{s}_{kind}_{a}_vs_{b}']=difference(a,b)
                effect=effects[f'{s}_{kind}_both_vs_{other}']
                gates[f'{s}_{kind}_gain']=bool(effect[0]>=(.10 if kind=='expansion' else .15) and effect[1]>0)
    tag='final' if finished else 'baseline'
    np.savez_compressed(root/f'{tag}-layouts.npz',**records)
    (root/f'{tag}.json').write_text(json.dumps(dict(systems=stats,effects=effects,gates=gates,retention=ret),indent=2)+'\n')


def qualify(root):
    result={}
    for s in (0,1):
        b=read(root/'upload',s);assert len(set(b['ids']))==192 and (b['ids']//1000000==439).all()
        index,n=table(b,4);v=index[:,:,0].flatten()
        assert (n>0).all() and set(b['key'][v,0])==set(b['ids']) and set(b['y'][v])=={0.,1.}
        pools={(row[0],row[5],int(y)) for row,y in zip(b['key'],b['y'],strict=True) if np.isfinite(y)}
        result[s]=dict(candidates=len(b['y']),readable=int(np.isfinite(b['y']).sum()),common_pools=len(n),
                       any_pools=len(pools),eligible_candidates_by_variant=n.sum(0).tolist())
    (root/'coverage.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--finished',action='store_true');p.add_argument('--qualify',action='store_true')
    a=p.parse_args()
    if a.qualify:qualify(a.root)
    else:run(a.root,a.finished)
