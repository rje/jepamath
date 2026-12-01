"""Replace the fresh cylinders with equal-footprint square prisms on identical planned paths."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import label
import torch

from dense_motion.original_count_transfer import assess
from dense_motion.repaint_folded_predict import predict_tracked
from dense_motion.shared_ownership_predict import predict
from dense_motion.visible_quantity_range import STOCKS, QUANTITIES, ARMS
from resize_lesson.render import build, scene, episode, RustBackend, jepamath_engine, downsample


def square_clip(base, row, angles, resize, empty, keep):
    xy = np.array(row['xy'])
    r0, r1 = np.array(row['r0']), np.array(row['r1'])
    radii = np.linspace(r0, r1 if resize else r0, len(xy))
    origin = np.array(base.scene.box.center)
    quats = [(np.cos(a/2), 0., 0., np.sin(a/2)) for a in angles]
    sims = []
    for centers, radii_at_pose in zip(xy, radii, strict=True):
        stock = [(origin+v, r, 'box') for v,r in zip(centers,radii_at_pose,strict=True)]
        ep = episode(base, 'matched square stock', stock)
        objects = []
        for obj, quat in zip(ep.objects, quats, strict=True):
            rad, height = obj.size
            half = np.sqrt(np.pi)*rad/2
            objects.append(obj.model_copy(update=dict(shape='box',size=(half,half,height),start_quat=quat)))
        sim = RustBackend(ep.model_copy(update=dict(objects=objects)), None)
        sim.step_to(.75)
        sims.append(sim.eng)
    images, seg = jepamath_engine.render_batch(sims)
    rgb = downsample(images,128)
    for im, mask in zip(rgb,seg,strict=True):
        ids = mask[::mask.shape[0]//128, ::mask.shape[1]//128]
        components,_ = label((abs(im.astype('i2')-empty).max(-1)>10)&keep,np.ones((3,3)))
        visible = set(np.flatnonzero(np.bincount(components.ravel())[1:]>=3)+1)
        if len(visible)!=len(angles):
            return None,'foreground separation'
        owners=[]
        for i in range(1,len(angles)+1):
            core=(ids==i)&keep
            if core.sum()<8:
                return None,'core visibility'
            belong=set(np.unique(components[core])) & visible
            if len(belong)!=1:
                return None,'ambiguous core'
            owners.extend(belong)
        if set(owners)!=visible:
            return None,'shared component'
    return rgb[::4],''


def stage(root,path):
    out=root/'films'/path.name
    if out.exists():
        return
    ident=int(path.stem)
    cell=(ident-672000000)//10000
    with np.load(path) as z:
        round_clips,empty,keep=(z[k] for k in ('clips','empty','keep'))
    _,meta,movies=build(ident,cell,True,stock_counts=STOCKS)
    np.testing.assert_array_equal(np.asarray(movies)[:,:,::4],round_clips)
    clips=np.zeros_like(round_clips)
    reasons=[]
    base=scene(ident,cell)
    for k,row in enumerate(meta['meta']):
        angles=np.random.default_rng([674,ident,k]).uniform(0,np.pi/2,len(row['r0']))
        reason=''
        for resize in (0,1):
            frames,reason=square_clip(base,row,angles,resize,empty,keep)
            if reason:
                break
            clips[k,resize]=frames
        if not reason:
            np.testing.assert_array_equal(clips[k,0,0],clips[k,1,0])
        reasons.append(reason)
    tmp=out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,clips=clips,empty=empty,keep=keep,reason=reasons)
    tmp.replace(out)


def score(root,p):
    torch.set_num_threads(1)
    dest=root/'scored'/p.name
    if dest.exists():
        return
    with np.load(p) as z:
        movies,empty,keep,reasons=(z[k] for k in ('clips','empty','keep','reason'))
    hits=np.zeros((8,2,2,2,2,4),bool)
    counts=np.full(hits.shape[:-1],-1,int)
    for k in np.flatnonzero(reasons==''):
        for arm_movie,seed in np.ndindex(2,2):
            movie=movies[k,arm_movie]
            methods=(predict(root.parent/'shared-ownership',movie,empty,keep,seed),
                     predict_tracked(root.parent,movie,empty,keep,seed,(612,614),'movie'))
            for arm,answers in enumerate(methods):
                for end,ans in enumerate(answers):
                    idx=k,arm_movie,seed,arm,end
                    hits[idx]=assess(movie[end*4],empty,keep,ans,STOCKS[k])
                    counts[idx]=ans['count']
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,hits=hits,counts=counts)
    tmp.replace(dest)


def run(root):
    root=root.resolve()
    parent=root.parent/'visible-quantity-range'
    assert json.loads((parent/'result.json').read_text())['qualified']
    (root/'films').mkdir(parents=True,exist_ok=True)
    (root/'scored').mkdir(exist_ok=True)
    paths=sorted((parent/'films').glob('*.npz'))
    assert len(paths)==32
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(stage,[root]*len(paths),paths))
    films=[root/'films'/p.name for p in paths]
    reasons=[]
    for p in films:
        with np.load(p) as z:
            reasons.append(z['reason'])
    reasons=np.array(reasons).reshape(32,4,2)
    keep=reasons==''
    by_cell=keep.any(2).reshape(4,8,4).sum(1)
    totals=keep.sum((0,2))
    adequate=bool((totals>=48).all() and (by_cell>=6).all())
    rejected={p.stem:{str(k):str(v) for k,v in enumerate(err.ravel()) if v} for p,err in zip(paths,reasons,strict=True) if np.any(err!='')}
    (root/'admission.json').write_text(json.dumps(dict(adequate=adequate,stocks=totals.tolist(),layouts_by_cell=by_cell.tolist(),rejections=rejected),indent=2)+'\n')
    if not adequate:
        return
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(score,[root]*32,films))
    paired=[]
    for src in (parent,root):
        rows=[]
        for p in paths:
            with np.load(src/'scored'/p.name) as z:
                rows.append(z['hits'].all((1,4)).reshape(4,2,2,2,4))
        paired.append((np.stack(rows)*keep[...,None,None,None]).sum(2))
    round_hits,square_hits=paired
    rng=np.random.default_rng(674)
    draw=np.concatenate([rng.integers(c*8,(c+1)*8,(5000,8)) for c in range(4)],axis=1)
    denom=keep.sum(2)[draw].sum(1)[...,None,None]
    def interval(v):
        return np.quantile(v[draw].sum(1)/denom,[.025,.975],axis=0)
    diff=square_hits[...,0].astype(int)-round_hits[...,0]
    ci=interval(square_hits[...,0])
    qualified=bool((square_hits[...,0].sum(0)[:,:,0]>=totals[:,None]*.8).all() and (ci[0,:,:,0]>=.75).all() and (diff.sum(0)[:,:,0]>=-.10*totals[:,None]).all())
    report=dict(qualified=qualified,quantities=QUANTITIES,readers=ARMS,stocks=totals.tolist(),round=round_hits[...,0].sum(0).tolist(),
                square=square_hits[...,0].sum(0).tolist(),square_interval=ci.tolist(),paired_interval=interval(diff).tolist(),
                square_coverage=square_hits[...,2].sum(0).tolist(),round_coverage=round_hits[...,2].sum(0).tolist())
    (root/'result.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root)
