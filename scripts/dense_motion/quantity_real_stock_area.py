"""Preflight a single area slope and lock anti-area comparisons before learned predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
from dense_motion.quantity_real_insert_source import read


def measurements(data,manifest):
    stocks=[]
    for row in manifest:
        if row['split']=='test':continue
        frames=np.stack([read(data/p) for p in row['frames']])
        residual=abs(frames.astype('i2')-frames[0]).max(-1).clip(0,48).mean((1,2))
        stocks.append(dict(group=row['group'],view=row['group'].split('/')[2],split=row['split'],area=residual.tolist()))
    return stocks


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('manifest',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    stocks=measurements(a.data,json.loads(a.manifest.read_text()))
    increases=np.concatenate([np.diff(r['area']) for r in stocks if r['split']=='train'])
    slope=float(increases.sum()/increases.dot(increases))
    summary={}
    for part in ('train','validation'):
        summary[part]={}
        for view in ('top','bottom'):
            rows=[r for r in stocks if r['view']==view and r['split']==part]
            area=np.array([r['area'] for r in rows]);pred=np.rint(area*slope)
            inverse=np.diff(area)<0
            summary[part][view]=dict(exact=float(np.mean(pred[:,1:]==np.arange(1,11))),mae=float(abs(pred[:,1:]-np.arange(1,11)).mean()),
                                     inversions=int(inverse.sum()),layouts=int(inverse.any(1).sum()),sequences=len(rows))
            for r,mask in zip(rows,inverse):r['inverted_end_stocks']=(np.flatnonzero(mask)+1).tolist()
    a.out.write_text(json.dumps(dict(slope=slope,scores=summary,stock=stocks),indent=2))
    print(slope,summary)
