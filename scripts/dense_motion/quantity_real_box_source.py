"""Verify genuine tabletop acquisition and audit an RGB-only box for event supervision."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from dense_motion.quantity_real_donor_quality import extract
from dense_motion.quantity_real_insert_source import read


def box(before,after):
    m=extract(before,after)
    y,x=np.where(m)
    if not len(y):return None
    return [max(0,int(y.min())-2),min(len(m),int(y.max())+3),
            max(0,int(x.min())-2),min(m.shape[1],int(x.max())+3)]


def audit(data,home):
    out=home/'quantity-local-real-stock';out.mkdir(exist_ok=True)
    arid=json.loads((home/'quantity-real-stock/verified-table-files.json').read_text())
    ycb=json.loads((home/'quantity-real-insertions/source.json').read_text())
    source=[r for r in arid if r['split']=='train']+[r for r in ycb if r['group'].startswith('YCB10/table/')]
    source=[dict(group=r['group'],frames=r['frames'],origin='empty tabletop',split='train') for r in source]
    assert len(source)==38
    rows=[];sheet=Image.new('RGB',(800,((len(source)+7)//8)*94),'white');ink=ImageDraw.Draw(sheet)
    for i,r in enumerate(source):
        paths=[data/k for k in r['frames']]
        assert len(paths)==11
        imgs=[read(p) for p in paths]
        sheet.paste(Image.fromarray(imgs[0]).resize((98,73)),(100*(i%8),94*(i//8)))
        name=r['group'].split('/')
        ink.text((100*(i%8),94*(i//8)+74),name[0]+'/'+name[2][0]+name[-2][-2:],fill='#162919')
        masks=[]
        for f in paths:
            with Image.open(f.parent.parent/'label'/f.name) as im:masks.append(np.array(im))
        for k in range(1,11):
            old=set(np.unique(masks[k-1]));ids=set(np.unique(masks[k]))
            assert len(ids-old)==1 and not old-ids
            actual=masks[k]==next(iter(ids-old));h,w=actual.shape
            assert (h,w)==(480,640)
            b=box(imgs[k-1],imgs[k]);coverage=0.;area=0.
            if b is not None:
                y0,y1,x0,x1=b
                coverage=actual[y0*5:y1*5,x0*5:x1*5].sum()/actual.sum()
                area=(y1-y0)*(x1-x0)/(96*128)
            rows.append(dict(group=r['group'],k=k,box=b,coverage=coverage,area=area,good=bool(coverage>=.95 and area<=.25)))
    sheet.save(out/'first-exposures.jpg')
    scores={}
    for domain in ('ARID20','YCB10'):
        scores[domain]={}
        for v in ('top','bottom'):
            r=[s for s in rows if s['group'].startswith(domain+'/table/'+v+'/')]
            scores[domain][v]=dict(n=len(r),good=sum(x['good'] for x in r),
                                    mean_coverage=float(np.mean([x['coverage'] for x in r])),mean_area=float(np.mean([x['area'] for x in r])))
    qualified=all(x['good']>=.9*x['n'] for group in scores.values() for x in group.values())
    (out/'source.json').write_text(json.dumps(source,indent=2))
    (out/'quality.json').write_text(json.dumps(dict(qualified=qualified,scores=scores,rows=rows),indent=2))
    print(qualified,scores)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('home',type=Path);a=p.parse_args()
    audit(a.data,a.home)
