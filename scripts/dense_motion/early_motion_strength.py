"""Can the same forecasts group all objects when their separation is more visible?"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache,partial
import itertools,json
from pathlib import Path

import numpy as np
import torch

from dense_motion.constant_area_fit import PairReader
from dense_motion.constant_movie_area import layout,InvalidMovie
from dense_motion.expected_motion_groups import describe
from dense_motion.forecast_threshold_trace import trace_layout
from dense_motion.sideways_contact_transfer import render
from dense_motion.three_cap_assembly import Reject


@lru_cache(maxsize=1)
def readers(root):
    source=root.parent/'expected-motion-groups'
    nets=[]
    for s in (0,1):
        net=PairReader()
        net.load_state_dict(torch.load(source/'results'/f'{s}-forecast.pt',map_location='cpu',weights_only=True))
        nets.append(net.eval())
    return nets,json.loads((source/'quality.json').read_text())['cutoff']


@torch.inference_mode()
def scene(root,panel,c,k,*,preserve_weak=False):
    home=root.parent;ident=panel*1000000+c*200000+k*1000
    source=home/'expected-motion-groups'/str(panel)/f'{ident}.npz'
    def strong(*args,**kwargs):
        f=render(*args,early_rotation=True,strength=.96,**kwargs)
        if len(args)==6 and not kwargs.get('edit',False):
            weak=render(*args,early_rotation=True,**kwargs)
            np.testing.assert_array_equal(f['movies'][:,:3],weak['movies'][:,:3])
            np.testing.assert_array_equal(f['movies'][0],weak['movies'][0])
        return f
    try:
        stats,tracks,truth,_=layout(home,panel,c,k,renderer=strong,independent_witness=True,observations=True)
        assert len(set(truth[0]))==1
        pairs=np.array(list(itertools.combinations(range(truth.shape[1]),2)))
        x,late,mag=describe(tracks,pairs)
        if panel in (509,511):
            with np.load(source) as d:
                weakx,weakmag,ref=d['x'],d['magnitude'],d['ref']
                np.testing.assert_array_equal(d['pairs'],pairs)
                swaps=stats['swapped_frames']+int(d['swaps'])
        else:
            chk,original,ref,_=layout(home,panel,c,k,renderer=partial(render,early_rotation=True),independent_witness=True,observations=True)
            weakx,_,weakmag=describe(original,pairs)
            swaps=stats['swapped_frames']+chk['swapped_frames']
        np.testing.assert_array_equal(ref[:,:,None]==ref[:,None,:],truth[:,:,None]==truth[:,None,:])
    except (InvalidMovie,Reject) as e:return dict(rejected=str(e),ident=ident)
    dest=root/str(panel);dest.mkdir(exist_ok=True)
    extra=dict(weak_x=weakx,weak_magnitude=weakmag) if preserve_weak else {}
    np.savez_compressed(dest/f'{ident}.npz',x=x,local=late,magnitude=mag,ref=truth,pairs=pairs,swaps=stats['swapped_frames'],**extra)
    heads,cut=readers(root)
    output=[]
    for feat,res in ((weakx,weakmag),(x,mag)):
        arms=[]
        for model in [None,*heads]:
            score=model(torch.from_numpy(feat)).numpy() if model else -res
            threshold=0 if model else float(np.nextafter(np.float32(-cut),np.float32(-np.inf)))
            flags,rates=trace_layout(score,threshold,truth,pairs)
            arms.append(np.r_[flags,rates])
        output.append(arms)
    return dict(ident=ident,parts=truth.shape[1],swaps=swaps,metrics=np.array(output).tolist())


def evaluate(root,panel,pool):
    n=64 if panel==552 else 96
    futures=[pool.submit(scene,root,panel,c,k) for c in range(4) for k in range(n//4)]
    rows=[f.result() for f in futures];ok=[v for v in rows if 'metrics' in v]
    data=np.zeros((n,2,3,7))
    for i,v in enumerate(rows):
        if 'metrics' in v:data[i]=v['metrics']
    summary={};bs=np.random.default_rng(panel).integers(n,size=(10000,n))
    for a,label in enumerate(('fixed_residual','weak_reader_0','weak_reader_1')):
        v=data[:,:,a];diff=v[:,1,:4]-v[:,0,:4]
        summary[label]=dict(complete=v[:,:,:4].sum(0).astype(int).tolist(),gains=diff.sum(0).tolist(),
                            intervals=np.quantile(diff[bs].sum(1),[.025,.975],axis=0).T.tolist(),rates=v[:,:,4:].mean(0).tolist())
    a=summary['fixed_residual'];swap=sum(x['swaps'] for x in ok)
    if panel in (509,511):
        trace=json.loads((root.parent/'forecast-threshold-trace'/f'{panel}.json').read_text())
        if len(ok)==n:
            for idx,name in enumerate(('weak_reader_0','weak_reader_1','fixed_residual')):
                np.testing.assert_array_equal(summary[name]['complete'][0],trace['systems'][f'{idx}_all']['complete'])
    result=dict(panel=panel,verified=len(ok),swaps=swap,strengths=[.48,.96],order=['fixed','per_layout','per_turn','per_clip'],
                rates=['one_clip_exact','pair_accuracy','within_pair_ranking'],systems=summary,
                fixed_reliable=bool(panel==552 and a['complete'][1][0]>=48),
                qualifies=bool(len(ok)>=(61 if n==64 else 90) and swap==0 and a['complete'][1][1]>=(40 if n==64 else 60)
                               and a['gains'][1]>=(8 if n==64 else 12) and a['intervals'][1][0]>0 and a['gains'][0]>=(4 if n==64 else 6)))
    np.savez_compressed(root/f'{panel}-layouts.npz',metrics=data)
    (root/f'{panel}.json').write_text(json.dumps(result,indent=2)+'\n')
    return result['qualifies']


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);args=p.parse_args()
    with ProcessPoolExecutor(8) as pool:
        gates=[evaluate(args.root,k,pool) for k in (509,511)]
        if all(gates):evaluate(args.root,552,pool)
