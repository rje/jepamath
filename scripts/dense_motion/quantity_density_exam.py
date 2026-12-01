"""Evaluate integrated density, localization, supplied-group diagnosis, and tray retention."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import center_of_mass,label,maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch

from dense_motion.quantity_density_fit import network
from dense_motion.quantity_flat_exam import decks
from dense_motion.quantity_flat_tiles import make
from dense_motion.quantity_range import prepare
from dense_motion.quantity_visual_code_score import project_units
from dense_motion.quantity_worked_exam import examine

MASS=2*np.pi*1.5**2
ARMS=('mixed','cylinder')


@lru_cache(None)
def load_model(root,arm,seed):
    torch.set_num_threads(1)
    net=network().eval()
    net.load_state_dict(torch.load(root/'results'/f'{seed}-{arm}.pt',weights_only=True,map_location='cpu'))
    return net


def locate(heat,truth):
    mask=(heat>=.4)&(maximum_filter(heat,size=5)==heat)
    cc,n=label(mask,np.ones((3,3)))
    if not n:return [0,0,len(truth)]
    peaks=np.array(center_of_mass(mask,cc,np.arange(1,n+1)))
    dist=cdist(peaks,truth);cost=np.where(dist<=3,dist,10000)
    a,b=linear_sum_assignment(cost);tp=int((dist[a,b]<=3).sum())
    return [tp,n,len(truth)]


@torch.inference_mode()
def layout(args):
    root,source,ident,tile,dest,*extra=args
    file=dest/f'{ident}.npz'
    if file.exists():return
    torch.set_num_threads(1)
    with np.load((source if tile else source/'films')/f'{ident}.npz') as z:
        keep=z['box'].repeat(8,0).repeat(8,1)&~z['hopper']
        images=z['clips'][:,[0,-1]].reshape(-1,128,128,3)
        delta=np.abs(images.astype('i2')-z['empty']).max(-1)*keep
    signal=delta.clip(0,48).astype('f')/48
    full=torch.from_numpy(signal[:,None]);truth=[];patches=[];counts=[]
    for n,(im,raw) in enumerate(zip(signal,delta)):
        cc,total=label(raw>10,np.ones((3,3)))
        groups=[j for j in range(1,total+1) if (cc==j).sum()>=3]
        assert len(groups)==(2 if tile else 4)+n//4
        centers=np.array(center_of_mass(raw>10,cc,groups))
        truth.append(centers);counts.append(len(groups))
        # Preserve weak antialiased edge pixels belonging to the corresponding visible component.
        from scipy.ndimage import distance_transform_edt
        if tile:
            near=distance_transform_edt(cc==0,return_distances=False,return_indices=True)
            owner=cc[tuple(near)]
            for j,(cy,cx) in zip(groups,centers):
                yy=int(round(cy));xx=int(round(cx))
                patches.append(np.pad(im*(owner==j),32)[yy:yy+64,xx:xx+64])
    v=[];isolated=[];location=[]
    arms=extra[0] if extra else ARMS
    for arm in arms:
        var=[];iso=[];pos=[]
        for seed in range(2):
            net=load_model(root.parent/'quantity-mixed-density' if arm=='prior' else root,
                           'mixed' if arm=='prior' else arm,seed)
            heat=torch.cat([net(batch).square() for batch in full.split(8)])[:,0].numpy()
            var.append(heat.sum(axis=(1,2))/MASS)
            pos.append([locate(h,c) for h,c in zip(heat,truth)])
            if tile:
                # Only this diagnostic uses known visible components.
                x=torch.tensor(np.stack(patches))[:,None]
                mass=torch.cat([net(batch).square().sum((1,2,3)) for batch in x.split(32)]).numpy()/MASS
                iso.append(np.add.reduceat(mass,np.r_[0,np.cumsum(counts)[:-1]]))
        v.append(np.array(var).T);location.append(np.stack(pos,axis=1))
        if tile:isolated.append(np.array(iso).T)
    area=(delta>10).sum(axis=(1,2))
    tmp=file.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,unit=v,supplied=isolated,localization=location,area=area)
    tmp.replace(file)


def tile_metrics(v,area,ids,bank):
    mem,paint,order,cells=decks(v,area,ids,bank);ordered=mem[np.arange(len(mem))[:,None],order]
    paint=np.take_along_axis(paint,order,axis=1)
    directions=[(q,r) for q in range(7) for r in (q-1,q+1) if 0<=r<7]
    hits=[];hard=[];coverage=[]
    for i,ident in enumerate(ids):
        other=cells!=(ident%1000000//10000)
        d=abs(v[i,:,:,:,None,:,None]-ordered[other].transpose(0,2,1)[None,None,None,:,:,:])
        win=d==d.min(-1,keepdims=True)
        actual=np.take_along_axis(win,np.arange(7)[:,None,None,None,None,None],axis=-1)[...,0]/win.sum(-1)
        hits.append(actual.mean(axis=(1,2,3)))
        hd=[];hc=[]
        for q,r in directions:
            delta=d[q,...,r]-d[q,...,q]
            sa=area[i,q,:,:,None]
            bad=abs(sa-paint[other,r])<abs(sa-paint[other,q])
            hc.append(bad.sum())
            hd.append(np.mean(((delta>0)+.5*(delta==0))[bad],axis=0) if bad.any() else [np.nan,np.nan])
        hard.append(hd);coverage.append(hc)
    hits=np.array(hits)
    return dict(accuracy=hits.mean(0).tolist(),by_palette=hits.reshape(4,6,7,2).mean(1).tolist(),
                mae=abs(v-np.arange(2,9)[None,:,None,None,None]).mean((0,2,3)).tolist(),
                area_disagreement=np.nanmean(hard,axis=0).tolist(),coverage=(np.array(coverage)>0).sum(0).tolist())


def tray_accuracy(v,ids):
    decks=v.reshape(12,2,4,2,2,2).mean(1)[:,:,:,0].transpose(0,2,1,3).reshape(24,4,2)
    cells=ids%1000000//10000
    hits=[]
    for i in range(len(ids)):
        dist=abs(v[i,:,:,1,:,None,None]-decks[cells!=cells[i]].transpose(2,0,1)[None,None])
        wins=dist==dist.min(-1,keepdims=True)
        credit=np.take_along_axis(wins,np.arange(4)[:,None,None,None,None],axis=-1)[...,0]/wins.sum(-1)
        hits.append(credit.mean(axis=(1,3)))
    return np.mean(hits,axis=0)


def score(home,tile_source,tray_source,reference,bank,tag,context=False):
    arms=('context','prior') if context else ARMS
    root=home/('quantity-context-density' if context else 'quantity-mixed-density');out=root/tag;out.mkdir(exist_ok=True)
    details={arm:{} for arm in arms}
    for tile,source in ((True,tile_source),(False,tray_source)):
        admission=json.loads((source/'admission.json').read_text());dest=out/('tile' if tile else 'tray')
        assert admission['qualified'];ids=np.array(admission['selected'])
        dest.mkdir(exist_ok=True)
        with ProcessPoolExecutor(4) as pool:list(pool.map(layout,[(root,source,i,tile,dest,arms) for i in ids]))
        full=[];iso=[];loc=[];area=[]
        for i in ids:
            with np.load(dest/f'{i}.npz') as z:
                full.append(z['unit']);iso.append(z['supplied']);loc.append(z['localization']);area.append(z['area'])
        for ai,arm in enumerate(arms):
            q=7 if tile else 4
            integrated=np.stack(full)[:,ai].reshape(24,q,2,2,2)
            v=np.stack(loc)[:,ai,...,1].reshape(integrated.shape) if context else integrated
            if tile:
                sizes=np.stack(area).reshape(24,7,2,2)
                metrics=tile_metrics(v,sizes,ids,bank)
                rates=np.stack(loc)[:,ai].reshape(4,6,-1,2,3).sum(axis=(1,2))
                metrics['location_f1']=(2*rates[...,0]/(rates[...,1]+rates[...,2])).tolist()
                if context:metrics['integral']=tile_metrics(integrated,sizes,ids,bank)
                metrics['supplied']=tile_metrics(np.stack(iso)[:,ai].reshape(v.shape),sizes,ids,bank)
                details[arm]['tile']=metrics
                if ai==0:operation=(v,sizes,ids.copy())
            else:
                old=[]
                for i in ids:
                    with np.load(reference/'features'/f'{i}.npz') as z:old.append(z['emb'][...,0])
                baseline=tray_accuracy(np.array(old).reshape(v.shape),ids);accuracy=tray_accuracy(v,ids)
                details[arm]['tray']=dict(accuracy=accuracy.tolist(),baseline=baseline.tolist(),difference=(accuracy-baseline).tolist())
                if context:details[arm]['tray']['integral_accuracy']=tray_accuracy(integrated,ids).tolist()
    m=details[arms[0]]['tile'];t=details[arms[0]]['tray']
    checks=dict(retrieval=np.min(m['accuracy'])>=.8,unseen_palettes=np.min(np.array(m['by_palette'])[[1,3]])>=.8,
                area=np.min(m['area_disagreement'])>=.75,coverage=np.min(m['coverage'])>=8,
                localization=np.min(m['location_f1'])>=.90,tray=np.min(t['accuracy'])>=.8 and np.min(t['difference'])>=-.050000001)
    if context:
        checks['gain_on_seven']=np.all(np.array(t['accuracy'])[-1]-np.array(details['prior']['tray']['accuracy'])[-1]>=[.10,.05])
    good=all(checks.values());d=dict(qualified=good,checks={k:bool(v) for k,v in checks.items()},arms=details,layouts_per_domain=24)
    (out/'decision.json').write_text(json.dumps(d,indent=2)+'\n')
    print(tag,good,d['checks'],flush=True)
    if good and tag=='independent':
        v,area,ids=operation;mem,_,order,cells=decks(v,area,ids,bank)
        quad=np.array([x for x in permutations(range(len(mem)),4) if len(set(cells[list(x)]))==4])
        ordered=mem[np.arange(len(mem))[:,None],order]
        examine(home,bank,data=(quad,[ordered[quad[:,r]] for r in range(4)]),dest=out/'operation')
    return good


def run(home,context=False):
    tile_bank,tray_bank=(788,790) if context else (780,782)
    if not score(home,home/'quantity-flat-772',home/'quantity-ending-confirm',
                 home/'quantity-ending-calibration/independent/perception',772,'development',context):return
    source=home/f'quantity-density-tiles-{tile_bank}';source.mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        rows=list(pool.map(make,[(source,tile_bank,c,k) for c in range(4) for k in range(8)]))
    sets=[[r for r in rows[c*8:c*8+8] if r] for c in range(4)]
    ids=[r for cell in sets for r in cell[:6]]
    (source/'admission.json').write_text(json.dumps(dict(qualified=len(ids)==24,selected=ids))+'\n')
    tray=home/f'quantity-density-tray-{tray_bank}';prepare(tray,tray_bank);a=json.loads((tray/'admission.json').read_text())
    if len(ids)!=24 or not a['qualified']:
        dest=home/('quantity-context-density' if context else 'quantity-mixed-density')/'independent';dest.mkdir(exist_ok=True)
        (dest/'decision.json').write_text(json.dumps(dict(qualified=False,reason='Physical admission missed'))+'\n')
        return
    ref=tray/'perception';project_units(home,tray,a,ref)
    score(home,source,tray,ref,tile_bank,'independent',context)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('--context',action='store_true');a=p.parse_args();run(a.home.resolve(),a.context)
