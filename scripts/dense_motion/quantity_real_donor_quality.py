"""Audit a frozen RGB cutout rule for constructing unit-preserving resizes."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label,median_filter
from dense_motion.quantity_real_insert_source import read


def extract(before,after):
    delta=after.astype('i2')-before
    motion=abs(delta-np.median(delta,axis=(0,1))).max(-1)
    cc,n=label(median_filter(motion>=24,size=3,mode='constant'),np.ones((3,3)))
    if n:
        sizes=np.bincount(cc.ravel())[1:];idx=int(np.argmax(sizes))
        if sizes[idx]>=6:return cc==idx+1
    return np.zeros(cc.shape,bool)


def audit(data,out):
    manifest=json.loads((out/'verified-table-files.json').read_text())
    rows=[]
    for group in manifest:
        if group['split']!='train':continue
        paths=[data/f for f in group['frames']]
        images=[read(p) for p in paths];masks=[read(p.parent.parent/'label'/p.name,True) for p in paths]
        for k in range(1,11):
            proposed=extract(images[k-1],images[k])
            added=np.setdiff1d(np.unique(masks[k]),np.unique(masks[k-1]));assert len(added)==1
            actual=masks[k]==added[0];overlap=(proposed&actual).sum()
            purity=overlap/max(int(proposed.sum()),1);coverage=overlap/actual.sum()
            rows.append(dict(group=group['group'],k=k,purity=purity,coverage=coverage,admitted=bool(purity>=.8 and coverage>=.7)))
    scores={}
    for v in ('top','bottom'):
        r=[x for x in rows if x['group'].split('/')[2]==v]
        scores[v]=dict(n=len(r),hits=sum(x['admitted'] for x in r),mean_purity=np.mean([x['purity'] for x in r]),mean_coverage=np.mean([x['coverage'] for x in r]))
    return dict(qualified=all(v['hits']>=.8*v['n'] for v in scores.values()),views=scores,rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('folder',type=Path);a=p.parse_args()
    r=audit(a.source,a.folder);(a.folder/'donor-quality.json').write_text(json.dumps(r,indent=2));print(r['qualified'],r['views'])
