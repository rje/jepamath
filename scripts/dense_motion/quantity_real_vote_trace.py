"""Track whether the frozen marks hit each physical object at arrival and afterward."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import maximum_filter,label
from dense_motion.quantity_real_insert_source import read
from dense_motion.quantity_real_vote_fit import VoteReader
from dense_motion.quantity_real_vote_exam import labels


def maxima(scores,k):
    # Rank the same local maxima including negative logits. Equal plateaus use one vote.
    eligible=scores==maximum_filter(scores,size=3,mode='constant',cval=-np.inf)
    regions,n=label(eligible,np.ones((3,3)))
    points=[tuple(np.argwhere(regions==i)[0]) for i in range(1,n+1)]
    points.sort(key=lambda pt:(-scores[pt],*pt))
    return points[:k]


@torch.inference_mode()
def trace(data,out):
    torch.set_num_threads(1)
    e=json.loads((out/'exam.json').read_text())['development']['locations']
    manifest=json.loads((out.parent/'quantity-real-stock/verified-table-files.json').read_text())
    nets=[];rows=[]
    for s in (0,1):
        net=VoteReader().eval();net.load_state_dict(torch.load(out/'results'/f'{s}-aligned.pt',map_location='cpu',weights_only=True));nets.append(net)
    for r in manifest:
        if r['split']!='validation':continue
        paths=[data/p for p in r['frames']]
        imgs=torch.from_numpy(np.stack([read(p) for p in paths])).permute(0,3,1,2).float()/255
        logits=[n(imgs,imgs[:1].expand_as(imgs)).numpy() for n in nets]
        before=set(np.unique(labels(paths[0])));support=before
        previous=[set(),set()];history=[set(),set()]
        states={v['k']:v['methods'] for v in e if v['group']==r['group']}
        for k,path in enumerate(paths[1:],1):
            mask=labels(path);visible=set(np.unique(mask));items=visible-support
            new=visible-before;assert len(new)==1 and len(items)==k
            for s,lg in enumerate(logits):
                def hits(pts):return {int(mask[2+20*y,2+20*x]) for y,x in pts}&items
                fixed=hits(states[k][2*s]['points']);oracle=hits(maxima(lg[k],k))
                rows.append(dict(group=r['group'],seed=s,k=k,arrival=int(bool(new&fixed)),older=len(fixed-new),
                                 prior_hits=len(previous[s]),lost=len(previous[s]-fixed),oracle=len(oracle),
                                 oracle_complete=int(len(oracle)==k),ever=len(history[s]|fixed)))
                previous[s]=fixed;history[s]|=fixed
            before=visible
    summary={}
    for s in (0,1):
        rr=[r for r in rows if r['seed']==s]
        summary[s]={key:sum(r[key] for r in rr) for key in ('arrival','older','prior_hits','lost','oracle','oracle_complete')}
        summary[s]['ever_by_end']=sum(r['ever'] for r in rr if r['k']==10)
    (out/'trace.json').write_text(json.dumps(dict(summary=summary,rows=rows),separators=(',',':')))
    print(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    trace(a.data,a.out)
