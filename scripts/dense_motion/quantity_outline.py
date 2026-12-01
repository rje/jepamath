"""Read total outline length from the scored frames without using physical IDs or model groups."""
import argparse
import json
from pathlib import Path
import numpy as np
from dense_motion.quantity_choices import summarize


def run(root):
    with np.load(root/'choices.npz') as z:
        ids,trials=z['ids'],z['trials']
    outline=[];count=[]
    for ident in ids:
        with np.load(root/'films'/f'{ident}.npz') as z:
            scenes=z['clips'][:,1,[0,-1]]
            fg=(abs(scenes.astype('i2')-z['empty']).max(-1)>10)&z['keep']
        fg=np.pad(fg,((0,0),(0,0),(1,1),(1,1)))
        outline.append((fg[...,1:,:]!=fg[...,:-1,:]).sum((-1,-2))+(fg[...,:,1:]!=fg[...,:,:-1]).sum((-1,-2)))
        with np.load(root/'groups'/f'{ident}.npz') as z:count.append(z['sizes'])
    length=np.stack(outline);counts=np.stack(count)
    _,i,k,j,a,l,b,n,m,f=trials.T
    margin=abs(length[i,k,0]-length[l,b,1])-abs(length[i,k,0]-length[j,a,1])
    ct=abs(counts[i,k,:,0]-counts[l,b,:,1])-abs(counts[i,k,:,0]-counts[j,a,:,1])
    select=(f==0)&(margin<0)
    size=[];queries=[];settings=[]
    for qty in (2,3,4,5):
        mask=select&(n==qty)
        size.append(int(mask.sum()));queries.append(len(set(zip(i[mask],k[mask]))));settings.append(len(set(ids[i[mask]]//10000)))
    ok=min(queries)>=12 and min(settings)==4
    result=dict(outline=summarize(trials,margin).tolist(),misleading_trials=size,queries=queries,settings=settings,adequate=ok)
    if ok:
        result['tally']=summarize(trials[select],ct[select]).tolist()
        path=root/'model-choices.npz'
        if path.exists():
            with np.load(path) as z:
                np.testing.assert_array_equal(trials,z['trials'])
                result['model_scores']=summarize(trials[select],z['margin'][select]).tolist()
    (root/'outline.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    run(p.parse_args().root)
