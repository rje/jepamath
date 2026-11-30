"""Test learned cue combination without a scene-specific decoding switch."""
import argparse
from itertools import product
from pathlib import Path
import json

import numpy as np

from dense_motion.chain_length_score import components,describe,draws,read
from dense_motion.conditional_image_model import ARMS,features,readers,votes
from dense_motion.departure_forecast_score import one_world
from dense_motion.five_cap_transfer import counts as five_counts

TRUTH=1+np.array([i.bit_count() for i in range(8)])


def world_counts(b,joins,shape):
    ids=b['ids'];mapping={v:i for i,v in enumerate(ids)}
    assert len(mapping)==64
    counts={k:np.full((64,n),-1) for k,n in shape.items()};off=0
    for ident,a,z,w,n,k,_ in b['rows']:
        sl=slice(off,off+k);off+=k
        row=counts[a,z];ix=mapping[ident],w
        assert row[ix]==-1
        row[ix]=components(n,b['pair'][sl][joins[sl]])[0]
    assert off==len(joins) and all((p>=0).all() for p in counts.values())
    return counts


def physical_queries(b,vote,settings=5):
    ids={v:i for i,v in enumerate(b['ids'])}
    exact=np.zeros((64,2,settings,8,4),bool);iou=np.zeros(exact.shape);seen=set();off=region=0
    for j,(ident,q,g,w,n,k,_) in enumerate(b['rows']):
        sl=slice(off,off+k);rs=slice(region,region+n);region+=n;off+=k
        _,parts=components(n,b['pair'][sl][vote[sl]])
        ix=ids[ident],q,g,w;assert ix not in seen;seen.add(ix)
        exact[ix],iou[ix],_=one_world(parts,b['anchors'][j],b['owner'][j],b['region_area'][rs],b['cap_overlap'][rs],b['event_overlap'][rs],b['cap_area'][j],b['event_area'][j])
    assert len(seen)==64*2*settings*8 and off==len(vote) and region==len(b['region_area'])
    return exact,iou


def measure(p,truth,rd,exclude_rigid=False):
    valid=np.arange(len(truth))!=0 if exclude_rigid else np.ones(len(truth),bool)
    hit=p[:,valid]==truth[valid];bits=(len(truth)-1).bit_length()
    changes=[describe(p[:,w+(1<<bit)]-p[:,w]==1,rd) for w in np.flatnonzero(valid) for bit in range(bits) if not w&(1<<bit)]
    v=dict(joint=describe(hit.all(1),rd),direct=describe(hit.mean(1),rd),changes=changes)
    return v, bool(v['joint'][0]>=.75 and v['direct'][0]>=.85 and min(y[0] for y in changes)>=.75), hit.all(1)


def score(root):
    home=root.parent;summary={};effect={};gate={};archive={}
    for s in (0,1):
        mot,app=readers(home,s)
        panels=[('typical',root/'crowd/held',446),('blue',root/'crowd/blue',446),('shapes',root/'assemblies/held',447),
                ('length',home/'five-cap-transfer/held',442),('query',home/'departure-forecast/held',441)]
        rd=draws(4,16,446671)
        hits={}
        for panel,folder,code in panels:
            b=read(folder,s);assert len(set(b['ids']))==64 and (b['ids']//1000000==code).all()
            old_ids=archive.setdefault(panel+'_ids',b['ids']);np.testing.assert_array_equal(b['ids'],old_ids)
            if panel=='blue':np.testing.assert_array_equal(b['ids'],archive['typical_ids'])
            masks=votes(root,features(b,mot,app),s)
            masks['departure']=b['y']==0
            for arm,join in masks.items():
                if panel=='query':
                    v,iou=physical_queries(b,join)
                    if arm=='fixed':
                        prior=np.load(home/'departure-forecast/final-layouts.npz');np.testing.assert_array_equal(v,prior[f'{s}_both_answers'])
                    for q,g in product((0,1),range(5)):
                        k=f'{s}_{panel}_{q}_{g}_{arm}';y=v[:,q,g];z=iou[:,q,g];hits[k]=y.all((1,2))
                        summary[k]=dict(joint=describe(hits[k],rd),direct=describe(y.mean((1,2)),rd),iou_pass=describe((z>=.75).mean((1,2)),rd))
                        gate[k]=bool(summary[k]['joint'][0]>=.75 and summary[k]['direct'][0]>=.85 and summary[k]['iou_pass'][0]>=.85)
                        archive[k]=y
                    continue
                if panel=='length':
                    data=five_counts(b,join)
                    if arm=='fixed':
                        pri=np.load(home/'five-cap-transfer/final-layouts.npz')
                        for (q,t,n),p in data.items():np.testing.assert_array_equal(p,pri[f'{s}_{q}_{t}_{n}_both'])
                elif panel=='shapes':
                    data=world_counts(b,join,{(q,g):8 for q,g in product((0,1),range(4))})
                else:
                    data=world_counts(b,join,{(m,n):2**n for m,n in product(range(3),(2,3))})
                for indices,p in data.items():
                    if panel=='length':truth=1+np.array([i.bit_count() for i in range(p.shape[1])])
                    elif panel=='shapes':truth=TRUTH
                    else:truth=indices[1]+np.array([i.bit_count() for i in range(p.shape[1])])
                    k=f'{s}_{panel}_'+'_'.join(map(str,indices))+'_'+arm
                    summary[k],gate[k],hits[k]=measure(p,truth,rd,panel=='shapes' and indices[1]>=2)
                    archive[k]=p
        for arm in ARMS:
            def pooled(panel,method):
                return np.mean([hits[f'{s}_{panel}_{m}_{n}_{method}'] for m,n in product(range(3),(2,3))],axis=0)
            for panel in ('typical','blue'):
                mean=pooled(panel,arm)
                k=f'{s}_{panel}_{arm}_average';effect[k]=describe(mean,rd);gate[k]=bool(mean.mean()>=.75)
                for other in ('fixed','chain_only','scores'):
                    if arm==other:continue
                    k=f'{s}_{panel}_{arm}_vs_{other}';v=effect[k]=describe(mean-pooled(panel,other),rd)
                    gate[k]=bool(v[0]>=.15 and v[1]>0)
            k=f'{s}_{arm}_paint';v=effect[k]=describe(pooled('blue',arm)-pooled('typical',arm),rd);gate[k]=bool(v[0]>=-.05)
            for k,x in hits.items():
                if k.endswith('_fixed') and any('_'+tag+'_' in k for tag in ('shapes','length','query')):
                    stem=k[:-5];v=effect[stem+arm+'_retention']=describe(hits[stem+arm].astype(float)-x,rd)
                    gate[stem+arm+'_retention']=bool(v[0]>=-.05)
    np.savez_compressed(root/'final-layouts.npz',**archive)
    (root/'final.json').write_text(json.dumps(dict(systems=summary,gates=gate,effects=effect),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    score(p.parse_args().root)
