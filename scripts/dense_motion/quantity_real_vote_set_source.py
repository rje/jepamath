"""Audit RGB-only survival of arrival marks for full crowded-set supervision."""
import argparse
import json
from pathlib import Path
import numpy as np
from dense_motion.quantity_real_insert_source import read
from dense_motion.quantity_real_vote_exam import labels
from dense_motion.quantity_scene_stock_data import groups


def patch(im,y,x):
    return im[max(0,y-2):y+3,max(0,x-2):x+3]


def run(data,home,out):
    t=json.loads(Path(__file__).with_name('real-vote-targets.json').read_text())
    setups=groups(json.loads((home/'quantity-local-real-stock/source.json').read_text()),'train')
    rows=[]
    for g,group in enumerate(sorted(setups)):
        for v,view in enumerate(('top','bottom')):
            paths=[data/p for p in setups[group][view]]
            images=[read(p).astype('i2') for p in paths];masks=[labels(p) for p in paths]
            alive=[];ids=[];points=[]
            for k in range(1,11):
                new=np.setdiff1d(np.unique(masks[k]),np.unique(masks[k-1]));assert len(new)==1
                point=t['points'][g][v][k-1][0];points.append(point);ids.append(int(new[0]))
                for i in range(k-1):
                    if not alive[i]:continue
                    y,x=[a*4 for a in points[i]]
                    shift=np.median(images[k]-images[i+1],axis=(0,1))
                    delta=patch(images[k],y,x)-patch(images[i+1],y,x)-shift
                    alive[i]=bool(np.abs(delta).mean()<=8)
                alive.append(True)
                distinct=len(set(map(tuple,points)))==k
                eligible=all(alive) and distinct
                correct=[int(masks[k][2+y*20,2+x*20])==i for (y,x),i in zip(points,ids)]
                rows.append(dict(group=group,view=view,k=k,alive=alive.copy(),correct=correct,eligible=eligible,all_correct=all(correct)))
    summary={}
    for view in ('top','bottom'):
        all_rows=[r for r in rows if r['view']==view and r['k']>=6]
        admitted=[r for r in all_rows if r['eligible']]
        summary[view]=dict(total=len(all_rows),admitted=len(admitted),correct=sum(r['all_correct'] for r in admitted))
    qualified=all(r['admitted']>=24 and r['correct']>=.9*r['admitted'] for r in summary.values())
    (out/'set-source.json').write_text(json.dumps(dict(qualified=qualified,summary=summary,rows=rows),separators=(',',':')))
    print(qualified,summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('home',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    run(a.data,a.home,a.out)
