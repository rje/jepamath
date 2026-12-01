"""Locate one insertion in paired real RGB exposures and audit the frozen teaching signal."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label, median_filter


def read(path, mask=False):
    with Image.open(path) as im:
        if mask:
            return np.array(im.resize((128,96),Image.Resampling.NEAREST))
        return np.array(im.convert('RGB').resize((128,96),Image.Resampling.LANCZOS))


def teaching_point(before,after):
    change=after.astype('i2')-before
    difference=abs(change-np.median(change,axis=(0,1))).max(-1)
    cc,n=label(median_filter(difference>=24,size=3,mode='constant'),np.ones((3,3)))
    if not n:return None
    areas=np.bincount(cc.ravel())[1:]
    if areas.max()<6:return None
    pixels=np.argwhere(cc==1+np.argmax(areas))
    return pixels[((pixels-pixels.mean(0))**2).sum(-1).argmin()]


def crops(frames,earlier,later,point):
    result=[]
    for i in (earlier,later):
        residual=abs(frames[i].astype('i2')-frames[0]).max(-1).clip(0,48).astype('u1')
        y,x=point
        result.append(np.pad(residual,((16,16),(16,16)))[y:y+32,x:x+32])
    return np.stack(result)


def study(data,out):
    manifest=json.loads((out/'source.json').read_text())
    cases=json.loads((out/'teaching-check.json').read_text())
    groups={r['group']:r for r in manifest if r['split']=='train'}
    checked=[]
    for group,k in cases:
        paths=[data/p for p in groups[group]['frames'][k-1:k+1]]
        point=teaching_point(*(read(p) for p in paths))
        before,after=[read(p.parent.parent/'label'/p.name,True) for p in paths]
        novel=np.setdiff1d(np.unique(after),np.unique(before))
        assert len(novel)==1,(group,k,novel)
        hit=point is not None and after[tuple(point)]==novel[0]
        checked.append(dict(group=group,k=k,point=point.tolist() if point is not None else None,hit=bool(hit)))
    ok=sum(r['hit'] for r in checked)
    result=dict(qualified=ok>=10,correct=ok,total=len(cases),cases=checked)
    if result['qualified']:
        rng=np.random.default_rng(1010)
        arms=[[],[]];skipped=[[],[]]
        for group,row in groups.items():
            frames=[read(data/p) for p in row['frames']]
            chronological=np.arange(1,11)
            shuffled=rng.permutation(chronological)
            while ((shuffled==chronological) | (shuffled==chronological-1)).any():shuffled=rng.permutation(chronological)
            for earlier in range(10):
                for arm,later in enumerate((chronological[earlier],shuffled[earlier])):
                    point=teaching_point(frames[earlier],frames[later])
                    if point is None:
                        skipped[arm].append([group,earlier,int(later)])
                    else:
                        arms[arm].append(crops(frames,earlier,later,point))
        upload=out/'upload';upload.mkdir(exist_ok=True)
        packed=upload/'real-crops.npz'
        np.savez_compressed(packed,paired=np.stack(arms[0]),shuffled=np.stack(arms[1]))
        result.update(pairs=list(map(len,arms)),skipped=skipped,sha256=hashlib.sha256(packed.read_bytes()).hexdigest())
    (out/'preflight.json').write_text(json.dumps(result,indent=2))
    print(ok,'/',len(checked),'qualified',result['qualified'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();study(a.data,a.out)
