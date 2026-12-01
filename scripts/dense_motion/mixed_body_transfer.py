"""Mixed scenes test growth conservation and a genuine +1 release in the same movie family."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import label
from dense_motion.repaint_folded_predict import predict_tracked
from dense_motion.three_cap_assembly import scene, box_tokens, hopper_px, rotation, window, render_rows, Reject
from dense_motion.two_groups import overlap
from dense_motion.original_count_transfer import assess


def film(ident, cell, rank):
    rng = np.random.default_rng(ident)
    b = scene(ident, cell)
    keep = window(dict(box=box_tokens(b), hopper=hopper_px(b, 128, 8)[0]))
    empty = render_rows(b, [[]])[0]
    theta = rng.uniform(0, 2*np.pi)
    spin = rng.choice([-1,1]) * rng.uniform(.23,.50)
    side = (-1,1)[(rank+cell)%2]
    offset = rng.uniform(-.009,.009,2)
    scale = rng.uniform(.90,1.1)
    cap = scale * rng.uniform(.010,.013)
    body = scale * rng.uniform(.015,.021)
    half_link = scale*.007
    cap_color = ((.9,.57,.15,1.), (.35,.8,.52,1.))[(rank+cell)%2]
    rod_color = (tuple(b.scene.box.color), cap_color)[(rank//2+cell)%2]
    limits = np.asarray(b.scene.box.inner_size)/2-.004
    shifts = rng.uniform(-.011,.011,(2,2))
    clips, masks, areas = [], [], []
    for grow, split in np.ndindex(2,2):
        stages, removals, sizes = [], [], []
        for f in range(5):
            t=f/4
            angle=theta+spin*t
            axis, normal = rotation(angle).T
            origin=offset+rotation(theta)[:,1]*.033*side+t*shifts[0]
            mid=offset-rotation(theta)[:,1]*.034*side+t*shifts[1]
            pieces=[]
            for sign in (-1,1):
                center=mid+sign*((cap+2*half_link)*axis+split*max(2*t-1,0)*.010*normal)
                pieces.append((center,np.array([cap,cap]),cap_color,angle))
                pieces.append((center-sign*(cap+half_link)*axis,np.array([half_link,.28*cap]),rod_color,angle))
            solid=(origin,np.array([body,body*.77])*(1+grow*.35*t),cap_color,angle)
            if any(overlap(solid,v) for v in pieces):
                raise Reject('overlap with intact solid')
            shapes=[solid,*pieces]
            if any((np.abs(p)+np.abs(rotation(a))@e>limits).any() for p,e,_,a in shapes):
                raise Reject('wall')
            owner=np.array([0,1,1,1+split,1+split])
            sizes.append(sum(4*np.prod(v[1]) for v in shapes))
            stages.append(shapes)
            if f in (0,4):
                removals.extend([[shape for shape,group in zip(shapes,owner,strict=True) if group!=i] for i in range(2+split)])
        rendered=render_rows(b,stages+removals)
        clip=rendered[:5]
        if ((np.abs(clip.astype(int)-empty).max(-1)>10)&~keep).any():
            raise Reject('outside observed tray')
        removed=rendered[5:].reshape(2,2+split,128,128,3)
        gone=np.abs(clip[[0,4],None].astype(int)-removed).max(-1)>10
        exclusive=gone & (gone.sum(1,keepdims=True)==1)
        if (exclusive.sum(axis=(-1,-2))<12).any():
            raise Reject('insufficient unique filmed removal evidence')
        ids=np.where(exclusive.any(1),1+exclusive.argmax(1),0)
        clips.append(clip);masks.append(ids);areas.append(sizes)
    clips=np.array(clips).reshape(2,2,5,128,128,3)
    np.testing.assert_array_equal(clips[:,:,0],np.broadcast_to(clips[0,0,0],clips[:,:,0].shape))
    sizes=np.array(areas).reshape(2,2,5)
    np.testing.assert_allclose(sizes[:,0],sizes[:,1])
    np.testing.assert_allclose(sizes[0],sizes[0,0,0])
    assert (sizes[1,:,-1]>sizes[0,:,-1]).all()
    return dict(clips=clips, empty=empty, keep=keep, owners=np.array(masks,dtype=np.uint8).reshape(2,2,2,128,128),areas=sizes)


def correct(answer, ids, n):
    xy=np.rint(answer['row_column_centers']).astype(int).reshape(-1,2)
    targets=ids[tuple(xy.T)]
    groups=answer['region_groups']
    return bool(set(targets)==set(range(1,n+1)) and answer['count']==n and len(set(zip(targets,groups,strict=True)))==n)


def mixed(root,c,k):
    torch.set_num_threads(1)
    ident=642000000+10000*c+k
    p=root/f'{ident}.npz';bad=p.with_suffix('.rejected')
    if p.exists() or bad.exists():return
    try:
        data=film(ident,c,k)
    except Reject as exc:
        bad.write_text(str(exc));return
    result=np.zeros((2,2,2,2,2),bool);counts=np.zeros_like(result,int);foreground=np.zeros((2,2),int)
    for grow,split in np.ndindex(2,2):
        clip=data['clips'][grow,split]
        delta=np.abs(clip[-1].astype(int)-data['empty']).max(-1)
        cc,_=label((delta>10)&data['keep'],np.ones((3,3)))
        foreground[grow,split]=(np.bincount(cc.ravel())[1:]>=3).sum()
        for s,whole in np.ndindex(2,2):
            out=predict_tracked(root.parent,clip,data['empty'],data['keep'],s,(612,614),'movie',whole_bodies=bool(whole))
            for end,ans in enumerate(out):
                counts[grow,split,s,whole,end]=ans['count']
                result[grow,split,s,whole,end]=correct(ans,data['owners'][grow,split,end],2+split)
    tmp=p.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**data,exact=result,counts=counts,foreground=foreground)
    tmp.replace(p)


def cylinders(root,path):
    torch.set_num_threads(1)
    dest=root/'cylinders'/path.name
    if dest.exists():return
    with np.load(path) as z:
        clips,empty,keep=(z[k] for k in ('clips','empty','keep'))
    with np.load(path.parent/'scored'/path.name) as z:
        outcome=np.repeat(z['hits'][...,0,None],2,axis=-1)
    for k,a,s in np.ndindex(8,2,2):
        clip=clips[k,a]
        out=predict_tracked(root.parent,clip,empty,keep,s,(612,614),'movie',whole_bodies=True)
        for d,ans in enumerate(out):
            outcome[k,a,s,d,1]=assess(clip[4*d],empty,keep,ans,3+k//4)[0]
    np.savez_compressed(dest,exact=outcome.all(axis=(1,3)))


def run(root):
    root.mkdir(exist_ok=True);prior=root.parent/'original-count-transfer'
    assert not json.loads((prior/'transfer.json').read_text())['qualified']
    (root/'cylinders').mkdir(exist_ok=True)
    originals=sorted(prior.glob('[0-9]*.npz'))
    with ProcessPoolExecutor(8) as pool:
        jobs=[pool.submit(mixed,root,c,k) for c,k in np.ndindex(4,4)]
        jobs.extend(pool.submit(cylinders,root,p) for p in originals)
        for job in jobs:job.result()
    paths=sorted(root.glob('[0-9]*.npz'));reject={p.stem:p.read_text() for p in root.glob('*.rejected')}
    assert len(paths)+len(reject)==16 and len(originals)==32
    records=[]
    for p in paths:
        with np.load(p) as z:records.append((z['exact'],z['counts'],z['foreground']))
    if not records:
        report=dict(attempted=16,verified=0,rejected=reject,qualified=False)
    else:
        corrects,counts,fg=(np.stack(x) for x in zip(*records,strict=True))
        full=corrects.all(axis=(1,2,5)).sum(0)
        release=(counts[:,:,1]-counts[:,:,0])==1
        growth=counts[:,0]==counts[:,1]
        exact_counts=counts==np.array([2,3])[None,None,:,None,None,None]
        c=[]
        for p in originals:
            with np.load(root/'cylinders'/p.name) as z:c.append(z['exact'])
        scores=np.stack(c).reshape(32,2,4,2,2).sum(axis=(0,2))
        checks=dict(admitted=len(paths)>=12,mixed=bool(((full[:,1]-full[:,0])>=2).all()),
                    fewer_overcounts=bool(128-scores[0,1,1] <= .5*(128-scores[0,1,0])),
                    four_retention=bool(((scores[1,:,1]-scores[1,:,0])>=-2).all()))
        report=dict(attempted=16,verified=len(paths),rejected=reject,methods=['frozen','whole_bodies'],
                    whole_layouts=full.tolist(),exact_counts_all=exact_counts.all((1,2,5)).sum(0).tolist(),
                    release_all=release.all((1,4)).sum(0).tolist(),growth_all=growth.all((1,4)).sum(0).tolist(),
                    cylinders=scores.tolist(),foreground_final_complete=int((fg==[2,3]).all((1,2)).sum()),
                    checks=checks,qualified=all(checks.values()))
    (root/'pilot.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
