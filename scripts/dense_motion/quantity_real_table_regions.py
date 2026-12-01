"""Compare the existing visual reader to fixed RGB and foreground grouping baselines."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import label, median_filter


def regions(mask):
    groups,n = label(median_filter(mask, size=3, mode='constant'), np.ones((3,3)))
    return int((np.bincount(groups.ravel(),minlength=n+1)[1:] >= 6).sum())


def read(table, scores):
    rows = []
    for scene in scores['sequences']:
        counts = []
        mask_cardinality = []
        for j,rel in enumerate(scene['paths']):
            p=table/rel
            with Image.open(p) as im:
                rgb=np.array(im.convert('RGB').resize((128,96),Image.Resampling.LANCZOS))
            with Image.open(p.parent.parent/'label'/p.name) as im:
                mask=np.array(im.resize((128,96),Image.Resampling.NEAREST))
            if j == 0:
                empty=rgb
                support=scene['label_ids'][0]
            counts.append([regions(abs(rgb.astype('i2')-empty).max(-1)>=24),
                           regions(~np.isin(mask,support))])
            mask_cardinality.append(len(set(scene['label_ids'][j])-set(support)))
        rows.append(dict(scene=scene['scene'],view=scene['view'],counts=counts,mask_cardinality=mask_cardinality))
    views={}
    for v in ('top','bottom'):
        r=[s for s in rows if s['view']==v]
        x=np.array([s['counts'] for s in r])
        views[v]=dict(stock=(x[:,1:]==np.arange(1,11)[None,:,None]).mean((0,1)).tolist(),
                      increment=(np.diff(x,axis=1)==1).mean((0,1)).tolist(),
                      mask_agreement=float((np.array([s['mask_cardinality'] for s in r])==np.arange(11)).mean()))
    return dict(order=['RGB regions','supplied foreground regions'],views=views,rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('scores',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    result=read(a.root,json.loads(a.scores.read_text()))
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(result['views'])
