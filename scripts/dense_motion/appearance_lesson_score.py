"""Evaluate appearance reads of original and unseen equal-material connector profiles."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from dense_motion.appearance_lesson_fit import read,model,inputs,ARMS
from dense_motion.assembly_score import components
from dense_motion.common_motion_score import TOTALS,draws,describe


@torch.inference_mode()
def scores(net,raw,arm):
    answer=[]
    for u in torch.from_numpy(raw).split(256):
        x=inputs(u,arm)
        p=sum(net(x.flip(dims) if dims else x).flatten().sigmoid() for dims in [(),(-1,),(-2,),(-1,-2)])*.25
        answer.append(p.numpy())
    return np.concatenate(answer)


def count(bank,join):
    pos=offset=0;pred=[];diagnostics=[]
    for ident,q,pr,w,n,n_pairs in bank['rows']:
        cut=slice(offset,offset+n_pairs);idx=bank['key'][cut]
        assert (idx[:,:4]==[ident,q,pr,w]).all()
        anchors=bank['anchor'][pos:pos+n]
        labels=np.array([0,w//2,w//2+w%2])
        known=np.flatnonzero(anchors>=0)
        complete=len(known)==len(set(anchors[known]))==n==3
        selected=idx[join[cut],-2:]
        total,parts=components(n,selected)
        cross=any(labels[anchors[a]]!=labels[anchors[b]] for a,b in selected if anchors[a]>=0 and anchors[b]>=0)
        split=not complete or any(labels[anchors[a]]==labels[anchors[b]] and parts[a]!=parts[b] for a in known for b in known)
        pred.append(total);diagnostics.append((complete,cross,split));pos+=n;offset+=n_pairs
    assert pos==len(bank['anchor']) and offset==len(bank['key'])==len(join)
    return np.array(pred),np.array(diagnostics)


def run(root,ready,partial=None):
    systems={};training={};effects={};invariance={};gates={};records={};coverage={}
    for s in (0,1):
        nets={}
        if ready or partial:
            train=read(root/'upload',s);y=train['y'];valid=np.isfinite(y)
            for name in ARMS:
                path=(partial or root/'results')/f'{s}-{name}.pt'
                if partial and not path.exists():continue
                net=nets[name]=model().eval()
                net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
                p=scores(net,train['x'],name);training[f'{s}_{name}']=float(.5*((p[valid&(y==0)]<.5).mean()+(p[valid&(y==1)]>=.5).mean()))
        basic=json.loads((root.parent/'common-motion/initial-results.json').read_text())['training'][str(s)]
        for cohort,nprof,base in [('held',3,425),('secondary',1,424)]:
            z=read(root/cohort,s);ids=z['ids']
            assert len(set(ids))==len(ids)==64 and np.all(ids//1000000==base)
            rd=draws(4,16,base*1000+211)
            rows=z['rows'].reshape(64,2,nprof,4,6)
            for i,q,pr,w in np.ndindex((64,2,nprof,4)):
                np.testing.assert_array_equal(rows[i,q,pr,w,:4],[ids[i],q,pr,w])
            refs={'departure':z['y']==0,'gap':z['gap'][:,0]>basic['cut']}
            refs.update({name:scores(net,z['x'],name)<.5 for name,net in nets.items()})
            for name,raw_join in refs.items():
                for visibility in (False,True):
                    join=raw_join&~z['gap'][:,1].astype(bool) if visibility else raw_join
                    tag=name+('_visible' if visibility else '')
                    raw,trace=count(z,join)
                    allpred=raw.reshape(64,2,nprof,4);diagn=trace.reshape(64,2,nprof,4,3)
                    for pr in range(nprof):
                        p=allpred[:,:,pr];hit=p==TOTALS
                        k=f'{cohort}_{s}_{pr}_{tag}'
                        invariance[k]=dict(both=[describe(col,rd) for col in hit.all(1).T],
                                           unchanged=[describe(col,rd) for col in (p[:,0]==p[:,1]).T])
                        if not visibility:
                            gates[k+'_scale']=bool(all(v[0]>=.85 for v in invariance[k]['both'])
                                                   and all(v[0]>=.90 for v in invariance[k]['unchanged']))
                        for q in (0,1):
                            key=f'{cohort}_{s}_{q}_{pr}_{tag}';ok=hit[:,q];records[key]=p[:,q]
                            diag=diagn[:,q,pr]
                            m=systems[key]=dict(direct=describe(ok.mean(1),rd),all_worlds=describe(ok.all(1),rd),
                                false_bridge=describe(diag[:,:,1].mean(1),rd),split_or_unmapped=describe(diag[:,:,2].mean(1),rd))
                            coverage[f'{cohort}_{s}_{q}_{pr}']=describe(diag[:,:,0].mean(1),rd)
                            changes=[describe(p[:,q,b]-p[:,q,a]==1,rd) for a,b in [(0,1),(0,2),(1,3),(2,3)]]
                            m['one_unit']=changes
                            gates[key]=bool(m['direct'][0]>=.85 and m['all_worlds'][0]>=.75 and all(v[0]>=.75 for v in changes))
            if ready:
                for q in (0,1):
                    for pr in range(nprof):
                        k=f'{cohort}_{s}_{q}_{pr}_'
                        for a,b in [('full','shuffled'),('rgb','shuffled'),('full','rgb')]:
                            left=(records[k+a]==TOTALS).all(1);right=(records[k+b]==TOTALS).all(1)
                            key=k+a+'_minus_'+b
                            effects[key]=describe(left.astype(float)-right,rd)
                            if b=='shuffled':gates[key]=bool(effects[key][0]>=.1 and effects[key][1]>0)
            records[cohort+'_ids']=ids
    tag='interim' if partial else 'final' if ready else 'controls'
    np.savez_compressed(root/f'{tag}-layouts.npz',**records)
    (root/f'{tag}-results.json').write_text(json.dumps(dict(systems=systems,training=training,effects=effects,
                                                            scale=invariance,gates=gates,coverage=coverage),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--ready',action='store_true')
    p.add_argument('--partial',type=Path)
    a=p.parse_args();run(a.root,a.ready,a.partial)
