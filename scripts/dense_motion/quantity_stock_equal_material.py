"""Compare one large versus four small copies with exactly identical photographed material."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from dense_motion.quantity_scene_stock_exam import networks
from dense_motion.quantity_real_insert_source import read


def donor(data,row):
    paths=[data/p for p in row['frames'][:2]]
    masks=[read(p.parent.parent/'label'/p.name,True) for p in paths]
    ids=np.setdiff1d(np.unique(masks[1]),np.unique(masks[0]));assert len(ids)==1
    mask=masks[1]==ids[0];y,x=np.where(mask)
    roi=np.s_[y.min():y.max()+1,x.min():x.max()+1]
    cut=read(paths[1])[roi];mask=mask[roi]
    size=tuple(max(1,round(side*10/max(mask.shape))) for side in mask.shape[::-1])
    tex=np.array(Image.fromarray(cut).resize(size,Image.Resampling.LANCZOS))
    ink=np.array(Image.fromarray(mask).resize(size,Image.Resampling.NEAREST))
    assert ink.any()
    return read(paths[0]),tex,ink


def place(image,occupied,tex,ink,site):
    y,x=site;h,w=ink.shape
    roi=np.s_[y-h//2:y-h//2+h,x-w//2:x-w//2+w]
    assert occupied[roi].shape==ink.shape and not occupied[roi][ink].any()
    image[roi][ink]=tex[ink];occupied[roi]|=ink


def render(bg,tex,ink,rng,j,common):
    grid=np.array([(y,x) for y in (22,48,74) for x in (20,49,78,107)])
    grid+=rng.integers(-2,3,grid.shape)
    sites=grid[rng.permutation(len(grid))]
    reference=bg.copy();occ=np.zeros(bg.shape[:2],bool)
    for site in sites[4:4+common]:place(reference,occ,tex,ink,site)
    imgs=[];masks=[]
    anchor=j%4
    for mode in ('initial','large','four'):
        frame=reference.copy();owned=occ.copy()
        if mode=='large':
            place(frame,owned,tex.repeat(2,0).repeat(2,1),ink.repeat(2,0).repeat(2,1),sites[anchor])
        else:
            for site in (sites[:4] if mode=='four' else [sites[anchor]]):place(frame,owned,tex,ink,site)
        imgs.append(frame);masks.append(owned)
    assert masks[1].sum()==masks[2].sum()
    def colors(k):
        triplets=imgs[k][masks[k]].astype('i4')
        return np.sort(triplets@np.array([65536,256,1]))
    assert np.array_equal(colors(1),colors(2))
    return imgs


@torch.inference_mode()
def audit(data,out,nets=None,order=None):
    torch.set_num_threads(1)
    if nets is None:nets=networks(out/'results')
    rows=[]
    manifest=json.loads((out/'verified-table-files.json').read_text())
    for idx,r in enumerate(v for v in manifest if v['split']=='validation'):
        bg,tex,ink=donor(data,r)
        for common in (0,3):
            for j in range(6):
                frames=render(bg,tex,ink,np.random.default_rng([1120,idx,common,j]),j+idx,common)
                x=torch.from_numpy(np.stack([bg,*frames])).permute(0,3,1,2).float()/255
                raw=[]
                for net in nets:
                    p=net(x,x[:1].expand_as(x));raw.append((p[1:]-p[0]).tolist())
                rows.append(dict(group=r['group'],common=common,layout=j,read=raw))
                if idx==0 and j==0 and common==0:
                    np.savez_compressed(out/'material-example.npz',rgb=np.stack(frames),values=raw)
    views={}
    for v in ('top','bottom'):
        rr=[r for r in rows if r['group'].split('/')[2]==v]
        x=np.array([r['read'] for r in rr]);stock=np.array([r['common'] for r in rr])[:,None]
        pred=np.rint(x)
        views[v]=dict(n=len(x),order=(x[:,:,2]>x[:,:,1]).mean(0).tolist(),delta=(x[:,:,2]-x[:,:,1]).mean(0).tolist(),
                      conservation=(pred[:,:,0]==pred[:,:,1]).mean(0).tolist(),both=((pred[:,:,1]==stock+1)&(pred[:,:,2]==stock+4)).mean(0).tolist())
    passed=all(r['order'][i]>=.9 and r['conservation'][i]>=.9 and r['both'][i]>=.8 for r in views.values() for i in (0,2))
    return dict(order=order or ['aligned0','shuffled0','aligned1','shuffled1'],views=views,qualified=passed,rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    r=audit(a.data,a.out);(a.out/'material.json').write_text(json.dumps(r,indent=2));print(r['views'],r['qualified'])
