"""Trace nearby-piece mergers and refine frozen object proposals with observed visual cores."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from scipy.ndimage import label, distance_transform_edt
from dense_motion.three_covers import build,partition,window,matched,load,FrozenModels,hidden,Reject
from dense_motion.four_covers import run as memory


def refine(regions, core):
    result=[]
    for region in regions:
        labels, total=label(region & core,structure=np.ones((3,3),dtype=bool))
        areas=np.bincount(labels.ravel(),minlength=total+1)
        keep=np.flatnonzero(areas[1:]>=max(8,.1*region.sum()))+1
        if len(keep)<2:
            result.append(region)
            continue
        seeds=np.where(np.isin(labels,keep),labels,0)
        indices=distance_transform_edt(seeds==0,return_distances=False,return_indices=True)
        assignment=seeds[tuple(indices)]
        result.extend(region & (assignment==k) for k in keep)
    return np.stack(result) if result else regions.copy()


@torch.inference_mode()
def cache(root,c,held):
    home=root.parent
    original=np.load(home/'four-covers/four'/f'{c}.npz')
    nets=[load(home/'thin-motion',s,'thin') for s in range(2)]
    head=FrozenModels(home)
    unit=np.load(home/'stock-invariance/results/directions.npz')
    if held:
        data={}; manifest=[]
    else:
        data=dict(original); manifest=list(data['ids'])
    details=[]
    by_arm={k:{} for k in ('original','color','confidence')}
    for rank in range(16):
        if held:
            for attempt in range(500):
                sid=391000000+200000*c+rank*1000+attempt
                try:
                    z=build(sid,c,rank,places=4)
                    break
                except Reject: pass
            else:raise RuntimeError((c,rank))
            manifest.append(sid)
            data.setdefault('xy',[]).append(np.array(z['centers'])/32)
            data.setdefault('max_rgb_difference',[]).append(z['cull_rgb_diff'])
        else:
            sid=int(manifest[rank])
            z=build(sid,c,rank,places=4)
        ims=z['glimpses']; truth=[m[:i%2+1] for i,m in enumerate(z['truth'])]
        change=abs(ims.astype(np.int16)-z['closed']).max(-1)>10
        col=[]
        for v,ch in zip(ims,change,strict=True):
            y,x=np.where(ch)
            local=v[y.min():y.max()+1,x.min():x.max()+1]
            median=np.median(local.reshape(-1,3),axis=0)
            col.append(abs(v.astype(float)-median).max(-1)>20)
        for s,net in enumerate(nets):
            if held:
                for k,v in [('verified',hidden(ims,z,s,head,regions=truth)),('future',hidden(z['future'],z,s,head,net))]:
                    data.setdefault(f'{k}{s}',[]).append(np.stack([a.sum(0) for a in v])@unit[f'resize{s}'])
            pred=net(torch.from_numpy(ims)).numpy()
            regs=[partition(a,window(z))[0] for a in pred]
            kept=[a[(a&ch).sum((1,2))>=.5*a.sum((1,2))] for a,ch in zip(regs,change,strict=True)]
            for i,(a,t) in enumerate(zip(kept,truth,strict=True)):
                if len(t)!=2:continue
                overlap=np.array([[np.sum(p&q)/q.sum() for q in t] for p in a]).reshape(-1,2)
                merge=bool((overlap>=.5).all(1).any())
                gap=distance_transform_edt(~t[0])[t[1]].min()
                hit=matched(a,t)
                bridge_area=None
                if merge:
                    main=a[np.flatnonzero((overlap>=.5).all(1))[0]]
                    bridge_area=int((main & ~t.any(0)).sum())
                details.append(dict(seed=s,layout=int(sid),slot=i//2,merge=merge,complete=bool(len(a)==2 and hit.all()),regions=len(a),gap=float(gap),outside_truth=bridge_area))
            arms={'original':kept,'color':[refine(a,core) for a,core in zip(kept,col,strict=True)]}
            if not held:arms['confidence']=[refine(a,p[0]>=np.log(9)) for a,p in zip(kept,pred,strict=True)]
            for k,rr in arms.items():
                m=by_arm[k]
                v=np.stack([u.sum(0) for u in hidden(ims,z,s,head,regions=rr)])@unit[f'resize{s}']
                correct=[len(a)==len(t) and matched(a,t).all() for a,t in zip(rr,truth,strict=True)]
                m.setdefault(f'complete{s}',[]).append(correct)
                m.setdefault(f'visible{s}',[]).append(v)
                if not held and k=='original':
                    np.testing.assert_array_equal(correct,original[f'complete{s}'][rank])
                    np.testing.assert_allclose(v,original[f'visible{s}'][rank],atol=1e-7)
    data['ids']=manifest
    for arm,d in by_arm.items():
        if not d:continue
        dest=root/arm/'four';dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/f'{c}.npz',**(data|d))
    (root/f'trace-{c}.json').write_text(json.dumps(details)+'\n')


def score(root,held):
    from dense_motion.four_covers import run
    for arm in ('original','color') if held else ('original','color','confidence'):
        run(root/arm,weights=root.parent/'revisit-gate/results/weights.npz',base=391 if held else 390)
    reference={s:np.concatenate([np.load(root/'original/four'/f'{c}.npz')[f'complete{s}'] for c in range(4)]).astype(bool) for s in (0,1)}
    out={}
    for s,base in reference.items():
        for arm in ('color',) if held else ('color','confidence'):
            correct=np.concatenate([np.load(root/arm/'four'/f'{c}.npz')[f'complete{s}'] for c in range(4)]).astype(bool)
            out[f'{s}_{arm}']=dict(initial_fail=int((~base).sum()),recovered=int((~base & correct).sum()),regressed=int((base & ~correct).sum()),initial_good=int(base.sum()),complete=int(correct.sum()),total=int(base.size),singleton_complete=int(correct[:,::2].sum()),double_complete=int(correct[:,1::2].sum()))
    d=json.loads((root/'color/summary.json').read_text())
    out['qualify']=bool(d['qualify'] and out['1_color']['recovered']>=.5*out['1_color']['initial_fail'] and all(out[f'{s}_color']['regressed']<=.01*out[f'{s}_color']['initial_good'] for s in (0,1)))
    (root/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--held',action='store_true')
    a=p.parse_args()
    if a.cell is None:score(a.root,a.held)
    else:cache(a.root,a.cell,a.held)
