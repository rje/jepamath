"""Check whether successive RGB teaching points still cover every physical item."""
import argparse
import json
from pathlib import Path

import numpy as np
from dense_motion.quantity_real_insert_source import read, teaching_point


def audit(data,manifest):
    all_rows=[]
    for r in manifest:
        if r['split']=='test':continue
        paths=[data/p for p in r['frames']]
        images=[read(p) for p in paths]
        masks=[read(p.parent.parent/'label'/p.name,True) for p in paths]
        points=[teaching_point(a,b) for a,b in zip(images,images[1:])]
        earlier=set(np.unique(masks[0]))
        support=earlier.copy()
        for k,mask in enumerate(masks[1:],1):
            visible=set(np.unique(mask))-support
            new=visible-earlier
            def target(p):return None if p is None else int(mask[tuple(p)])
            aligned=list(map(target,points[:k]))
            reversed_ids=list(map(target,points[::-1][:k]))
            all_rows.append(dict(group=r['group'],split=r['split'],view=r['group'].split('/')[2],k=k,
                                 point=None if points[k-1] is None else points[k-1].tolist(),
                                 localized=len(new)==1 and target(points[k-1]) in new,
                                 complete=len(visible)==k and set(aligned)==visible,
                                 reversed=len(visible)==k and set(reversed_ids)==visible,
                                 visible=len(visible),distinct_hits=len(set(aligned)&visible)))
            earlier=visible
    return all_rows


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('folder',type=Path);a=p.parse_args()
    rows=audit(a.data,json.loads((a.folder/'source.json').read_text()))
    scores={}
    for s in ('train','validation'):
        scores[s]={}
        for v in ('top','bottom'):
            r=[x for x in rows if x['split']==s and x['view']==v]
            scores[s][v]={k:np.mean([x[k] for x in r]) for k in ('localized','complete','reversed')}
            scores[s][v].update(n=len(r),complete_by_stock=[np.mean([x['complete'] for x in r if x['k']==k]) for k in range(1,11)])
    passed=all(v['localized']>=.90 and v['complete']>=.80 for v in scores['validation'].values())
    (a.folder/'scene-targets.json').write_text(json.dumps(dict(qualified=bool(passed),scores=scores,rows=rows),indent=2))
    print(scores,passed)
