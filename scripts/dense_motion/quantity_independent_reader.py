"""Audit a frozen visual counting unit on matched frames from the independent IntPhys renderer."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label
import torch
from dense_motion.quantity_density_exam import load_model
from dense_motion.quantity_product_source import peaks


def frame(scene,clip,time,kind):
    path=scene/str(clip)/kind/f'{kind}_{time:03}.png'
    with Image.open(path) as image:return np.array(image.convert('RGB' if kind=='scene' else 'L'))


def insertion(hi,lo):
    count=np.bincount((hi.astype('i4')*256+lo).ravel(),minlength=65536).reshape(256,256)
    high=np.flatnonzero(count.sum(1));low=np.flatnonzero(count.sum(0))
    if len(high)!=len(low)+1:return None
    mapping=count[high].argmax(1)
    if set(mapping)!=set(low):return None
    for row,h in enumerate(high):
        area=count[h].sum()
        if not 64<=area<=8192 or (mapping==mapping[row]).sum()!=2:continue
        if count[h].max()/area<.98:continue
        unmatched=(count[high].sum(1)-count[high].max(1))
        if (unmatched.sum()-unmatched[row])/(hi.size-area)>.005:continue
        mask=hi==h
        if mask[[0,-1],:].any() or mask[:,[0,-1]].any():continue
        if label(mask,np.ones((3,3)))[1]!=1:continue
        return mask
    return None


def small(image):
    return np.asarray(Image.fromarray(image).resize((128,128),Image.Resampling.BILINEAR))


@torch.inference_mode()
def evaluate_family(args):
    home,scene,root=args;idx=int(scene.name);torch.set_num_threads(1)
    rng=np.random.default_rng([988,idx]);samples=[]
    for t in rng.permutation(np.arange(11,100,5)):
        masks=[frame(scene,i,t,'masks') for i in range(1,5)]
        pairs=list(itertools.combinations(range(4),2));rng.shuffle(pairs)
        for a,b in pairs:
            x,y=masks[a],masks[b]
            if np.unique(x).size<np.unique(y).size:a,b=b,a;x,y=y,x
            target=insertion(x,y)
            if target is None:continue
            hi,lo=[frame(scene,i+1,t,'scene') for i in (a,b)]
            diff=abs(hi.astype('i2')-lo).max(2)
            if diff[target].mean()<=8 or (diff[~target]<=8).mean()<.98:continue
            samples.append((int(t),a+1,b+1,hi,lo,target));break
        if len(samples)==4:break
    if not samples:return dict(family=idx,samples=[])
    out=[]
    for n,(t,a,b,high,low,mask) in enumerate(samples):
        initial=np.stack([small(frame(scene,j,k,'scene')) for j in (a,b) for k in range(1,6)])
        reference=np.median(initial,axis=0)
        hi,lo=small(high),small(low)
        raw=np.stack([abs(view-reference).max(2) for view in (hi,lo)])
        pair=abs(hi.astype('i2')-lo).max(2);sil=small(mask.astype('uint8')*255)
        signal=np.stack([*raw,pair,sil]).clip(0,48).astype('f')/48
        counts=[]
        for s in (0,1):
            detector=load_model(home/'quantity-high-stock','context',s)
            heat=detector(torch.tensor(signal[:,None])).square()[:,0].numpy()
            counts.append([peaks(view) for view in heat])
        area=(raw>=48).sum((1,2))
        out.append(dict(time=t,higher=a,lower=b,counts=counts,area_order=float(np.sign(area[0]-area[1])),
                        size=int(mask.sum()),area_counts=area.tolist()))
        if n==0:np.savez_compressed(root/f'family-{idx}.npz',high=high,low=low,reference=reference.astype('u1'),mask=mask)
    return dict(family=idx,samples=out)


def run(home,source):
    root=home/'quantity-independent-reader';root.mkdir(exist_ok=True)
    scenes=sorted(source.glob('[0-9][0-9]'));assert len(scenes)==30
    with ProcessPoolExecutor(8) as pool:families=list(pool.map(evaluate_family,[(home,s,root) for s in scenes]))
    split=[]
    for parity in (1,0):
        by_family=[]
        for family in families:
            if family['family']%2!=parity or not family['samples']:continue
            cs=np.array([x['counts'] for x in family['samples']]);delta=cs[:,:,0]-cs[:,:,1]
            area=np.mean([s['area_order']>0 for s in family['samples']])
            by_family.append(np.array([(delta==1).mean(0),(delta>0).mean(0),(delta==0).mean(0),(delta<0).mean(0),
                (cs[:,:,2]==1).mean(0),(cs[:,:,3]==1).mean(0),[area,area]]))
        means=np.mean(by_family,axis=0) if by_family else np.zeros((7,2))
        split.append(dict(families=len(by_family),scores=means.tolist()))
    result=dict(qualified=all(s['families']>=10 and min(s['scores'][0])>=.9 for s in split),
                metrics=['exact increment','ordered','tied','reversed','paired difference one peak','silhouette one peak','area ordered'],
                split_names=['odd','even'],splits=split,selected=sum(len(f['samples']) for f in families),families=families)
    (root/'audit.json').write_text(json.dumps(result,indent=2));print(result['qualified'],result['selected'],split,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('source',type=Path);a=p.parse_args()
    run(a.home.resolve(),a.source.resolve())
