"""Test fixed appearance tracking for later views of a physically inserted item."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from dense_motion.quantity_real_insert_source import read, teaching_point


def window(image,y,x):
    return np.pad(image,5,mode='edge')[y:y+11,x:x+11]


def follow(template,gray,point):
    if template.std()==0:return point
    y,x=point
    lo=max(0,y-8),max(0,x-8)
    hi=min(gray.shape[0]-1,y+8),min(gray.shape[1]-1,x+8)
    search=np.pad(gray,5,mode='edge')[lo[0]:hi[0]+11,lo[1]:hi[1]+11]
    score=cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED)
    cand=np.argwhere(score==score.max())+lo
    return tuple(cand[((cand-point)**2).sum(1).argmin()])


def audit(data,groups):
    rows=[]
    for group in groups:
        paths=sorted((data/group).glob('*.png'))[:11]
        if len(paths)<11:continue
        imgs=[read(p) for p in paths];masks=[read(p.parent.parent/'label'/p.name,True) for p in paths]
        old=set(np.unique(masks[0]));support=old.copy();tracks=[]
        for k in range(1,11):
            current=set(np.unique(masks[k]));born=current-old
            if len(born)!=1:raise ValueError((group,k,born))
            gray=cv2.cvtColor(imgs[k],cv2.COLOR_RGB2GRAY)
            for obj in tracks:
                if obj['loc'] is not None:obj['loc']=follow(obj['patch'],gray,obj['loc'])
            p=teaching_point(imgs[k-1],imgs[k])
            loc=None if p is None else tuple(p)
            tracks.append(dict(id=born.pop(),initial=loc,loc=loc,patch=None if loc is None else window(gray,*loc)))
            def identity(pt):return None if pt is None else int(masks[k][pt])
            measures={}
            for name,key in [('fixed','initial'),('tracked','loc')]:
                got=[identity(t[key]) for t in tracks]
                measures[name]=dict(complete=set(got)==current-support and len(current-support)==k,
                                    identities=sum(t['id']==v for t,v in zip(tracks,got) if v is not None))
            rows.append(dict(group=group,view=group.split('/')[2],k=k,birth_hit=identity(loc)==tracks[-1]['id'] if loc else False,**measures))
            old=current
    summary={}
    for view in ('top','bottom'):
        subset=[r for r in rows if r['view']==view]
        summary[view]={a:dict(complete=float(np.mean([r[a]['complete'] for r in subset])),
                              identity=sum(r[a]['identities'] for r in subset)/sum(r['k'] for r in subset)) for a in ('fixed','tracked')}
        summary[view].update(n=len(subset),birth_hit=float(np.mean([r['birth_hit'] for r in subset])))
    passed=all(v['tracked']['complete']>=.8 and v['tracked']['complete']-v['fixed']['complete']>=.1-1e-10 for v in summary.values())
    return dict(qualified=passed,views=summary,rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    m=json.loads((a.out/'source.json').read_text())
    result=audit(a.data,[r['group'] for r in m if r['split']=='train'])
    (a.out/'tracking-development.json').write_text(json.dumps(result,indent=2,default=lambda v:v.item()))
    print(result['qualified'],result['views'])
