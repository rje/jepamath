"""Audit existing higher-stock and new-floor sequences for RGB-only event supervision."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt,maximum_filter
from dense_motion.quantity_real_vote_exam import labels
from dense_motion.quantity_real_insert_source import read
from dense_motion.quantity_real_donor_quality import extract
from dense_motion.quantity_real_vote_set_source import patch
from dense_motion.quantity_temporal_real_units import residual


def arrival_point(before,after):
    region=extract(before,after)
    y,x=np.where(region)
    if not len(y):return None
    y0,y1=max(0,y.min()-2),min(96,y.max()+3);x0,x1=max(0,x.min()-2),min(128,x.max()+3)
    yy,xx=np.mgrid[:24,:32]*4
    allowed=(yy>=y0)&(yy<y1)&(xx>=x0)&(xx<x1)
    depth=distance_transform_edt(region)[::4,::4]
    if depth[allowed].max()==0:depth=-((yy-(y0+y1-1)/2)**2+(xx-(x0+x1-1)/2)**2)
    return list(map(int,np.unravel_index(np.where(allowed,depth,-np.inf).argmax(),allowed.shape)))


def audit(data,home):
    out=home/'quantity-event-slots'
    old=json.loads((home/'quantity-local-real-stock/source.json').read_text())
    sequences=[('late-table',data/r['group'],10) for r in old if r['group'].startswith('ARID20/table/')]
    sequences.extend(('floor',p,0) for p in sorted((data/'YCB10/floor').rglob('rgb')))
    rows=[];manifest=[]
    for source,folder,start in sequences:
        paths=sorted(folder.glob('*.png'))[start:]
        assert len(paths)==(11 if source=='late-table' else 10)
        images=[read(p).astype('i2') for p in paths];masks=[labels(p) for p in paths]
        name=str(folder.relative_to(data));view=name.split('/')[2]
        ref=str(sorted(folder.glob('*.png'))[0].relative_to(data))
        manifest.append(dict(source=source,group=name,reference=ref,frames=[str(p.relative_to(data)) for p in paths]))
        ids=[];loss=[];points=[]
        for k,(a,b) in enumerate(zip(images,images[1:])):
            prior=set(np.unique(masks[k]));following=set(np.unique(masks[k+1]))
            new=following-prior;ids.append(int(next(iter(new))) if len(new)==1 else None)
            loss.append(len(prior-following));points.append(arrival_point(a,b))
        for d in (1,2):
            for k in range(len(paths)-d):
                marks=points[k:k+d];items=ids[k:k+d];known=None not in items and len(set(items))==d
                valid=maximum_filter(residual(images[k+d],images[k]),3)[::4,::4]>=12
                gt=masks[k+d][2::20,2::20]
                admitted=all(p is not None for p in marks)
                if d==2 and admitted:
                    mid=images[k+1];hi=images[k+d];y,x=np.array(marks[0])*4
                    drift=np.median(hi-mid,axis=(0,1))
                    admitted=bool(abs(patch(hi,y,x)-patch(mid,y,x)-drift).mean()<=8 and abs(np.array(marks[0])-marks[1]).max()>1)
                correct=admitted and known and all(int(gt[y,x])==v for (y,x),v in zip(marks,items))
                reachable=known and all((valid&(gt==v)).any() for v in items)
                visible=admitted and all(valid[y,x] for y,x in marks)
                rows.append(dict(source=source,group=name,view=view,k=k,d=d,points=marks,known=known,lost_old=sum(loss[k:k+d]),
                                 accepted=admitted,correct=correct,reachable=reachable,targets_visible=visible))
    summary={};qualified={}
    for source in ('late-table','floor'):
        summary[source]={}
        for view in ('top','bottom'):
            summary[source][view]={}
            for d in (1,2):
                rr=[r for r in rows if r['source']==source and r['view']==view and r['d']==d]
                summary[source][view][d]=dict(n=len(rr),**{f:sum(r[f] for r in rr) for f in ('known','accepted','correct','reachable','targets_visible','lost_old')})
        qualified[source]=all(r['accepted']>=(r['n'] if d==1 else .5*r['n']) and r['correct']>=.9*r['accepted'] and
                             r['reachable']>=.95*r['n'] and (d==1 or r['targets_visible']>=.9*r['accepted'])
                             for v in summary[source].values() for d,r in v.items())
    (out/'extra-source.json').write_text(json.dumps(dict(qualified=qualified,summary=summary,manifest=manifest,rows=rows),separators=(',',':'),default=lambda v:v.item()))
    print(qualified,summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('home',type=Path);a=p.parse_args();audit(a.data,a.home)
