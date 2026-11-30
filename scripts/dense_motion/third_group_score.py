"""Compare two and three moving groups in the identical physical setting."""
from itertools import product
import argparse,json
from pathlib import Path
import numpy as np
from dense_motion.rigid_distance import tally
from dense_motion.crowded_binding_score import decisions,load_models
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe


def run(root,base=411,reference=None):
    home=next(d for d in root.resolve().parents if (d/'crowded-binding').is_dir())
    old,new=load_models(home/'crowded-binding')
    rd=draws(4,16,base*1000+351)
    predictions={};diagnostics={};ids=[]
    for c in range(4):
        b=np.load(root/f'cell-{c}.npz')
        for rank,ident in enumerate(b['ids']):
            ids.append(ident)
            for n in (2,3):
                for s in (0,1):
                    pp=[];qq=[]
                    for i,w in enumerate(product((0,1),repeat=n)):
                        detail={}
                        counts,cross=decisions(new[s],b[f'{s}_{n}_{rank}'][i],b[f'physical{n}'][rank,i],
                                               old[s],w,detail)
                        if reference is not None:
                            counts['rigid_distance']=tally(b[f'{s}_{n}_{rank}'][i],reference[str(s)]['threshold'])
                        pp.append(counts)
                        qq.append({a:[detail[a]['mapped_start'],cross[a],detail[a]['missed_rigid'],
                                      detail[a]['required']] for a in detail})
                    for k in pp[0]:predictions.setdefault(f'{s}_{n}_{k}',[]).append([v[k] for v in pp])
                    for k in qq[0]:diagnostics.setdefault(f'{s}_{n}_{k}',[]).append([v[k] for v in qq])
    assert len(set(ids))==64 and all(i//1000000==base for i in ids)
    data={};extra={};effects={};gates={}
    for k,v in predictions.items():
        s,size,arm=k.split('_',2);n=int(size)
        worlds=np.array(list(product((0,1),repeat=n)))
        p=np.array(v)
        hit=p==n+worlds.sum(1)
        d=data[k]=dict(direct=describe(hit.mean(1),rd),all_worlds=describe(hit.all(1),rd))
        for i,w in enumerate(worlds):
            for pos in np.flatnonzero(w==0):
                j=i+2**(n-pos-1)
                d[f'unit_{i}_{j}']=describe(p[:,j]-p[:,i]==1,rd)
        if arm in ('pair_future','context_future'):
            gates[k]=d['direct'][0]>=.85 and d['all_worlds'][0]>=.75 and min(v[0] for nm,v in d.items() if nm.startswith('unit_'))>=.75
        if n==3:
            base=np.array(predictions[f'{s}_2_{arm}'])==[2,3,3,4]
            for suffix,change in [('direct',hit.mean(1)-base.mean(1)),('third_rigid',hit[:,::2].all(1).astype(float)-base.all(1)),
                                  ('third_loose',hit[:,1::2].all(1).astype(float)-base.all(1))]:
                effects[f'{s}_{arm}_{suffix}']=describe(change,rd)
    for k,v in diagnostics.items():
        a=np.array(v,dtype=float)
        extra[k]=dict(mapped_start=describe(a[:,:,0].mean(1),rd),cross_group=describe(a[:,:,1].mean(1),rd),
                      missed_rigid_fraction=describe(a[:,:,2].sum(1)/a[:,:,3].sum(1),rd))
    np.savez_compressed(root/'layouts.npz',ids=ids,**predictions,**{'diag_'+k:v for k,v in diagnostics.items()})
    (root/'summary.json').write_text(json.dumps(dict(systems=data,diagnostics=extra,effects=effects,gates=gates),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    run(p.parse_args().root)
