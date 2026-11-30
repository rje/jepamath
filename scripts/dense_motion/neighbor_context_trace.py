"""Locate errors of the context reader on its own and on separate movies."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from dense_motion.count_or_membership import cut
from dense_motion.group_consistency import correct
from dense_motion.learn_directional_motion import features
from dense_motion.localized_probes import read
from dense_motion.neighbor_context import Reader,adjacency
from dense_motion.passive_proposal_ceiling import outcome


@torch.inference_mode()
def trace(root,panel):
    home=root.parent;prefix='selected-lesson' if panel==509 else 'stopping'
    nets={}
    for s in (0,1):
        for name in ('local','context'):
            ck=torch.load(root/'results'/f'{s}-{name}.pt',weights_only=True,map_location='cpu')
            net=Reader(len(ck['center']),name=='context');net.load_state_dict(ck);nets[s,name]=net.eval()
    values=defaultdict(list);pairs=defaultdict(lambda:np.zeros((2,3),int))
    files=sorted((home/f'{prefix}-{panel}-lateral').glob('*.pkl.gz'));assert len(files)==96
    for file in files:
        flags=defaultdict(lambda:np.ones(5,bool))
        rows=read(file)['rows']
        for (s,q,t,d,w),r in rows.items():
            assert (r['tr']>=0).all() and np.array_equal(r['tr'],rows[s,1-q,t,d,w]['tr'])
            x=torch.from_numpy(features(r))[None];a=torch.from_numpy(adjacency(r['pair'])).float()[None]
            base,score=[nets[s,name](x,a)[0].numpy() for name in ('local','context')]
            join=score>0;obs=np.isfinite(r['y']);taught=r['y']==0
            repaired=np.where(obs,taught,join)
            yes,_=cut(r,score)
            flags[s,q]&=[correct(r,base>0),correct(r,join),yes,correct(r,repaired),outcome(r)=='possible']
            for y in (0,1):
                sel=obs&(taught==y)
                pairs[s,q][y]+=[sel.sum(),(sel&((base>0)==y)).sum(),(sel&(join==y)).sum()]
        for k,v in flags.items():values[k].append(v)
    data={f'{s}_{q}':dict(layouts=np.sum(v,axis=0).astype(int).tolist(),labels=pairs[s,q].tolist()) for (s,q),v in values.items()}
    if panel==512:
        regular=json.loads((root/'512.json').read_text())['systems']
        for k,v in data.items():assert v['layouts'][:2]==regular['lateral_'+k]['complete'][1:]
    return dict(panel=panel,order=['local','context','given_count','replace_film_labeled_edges','region_limit'],
                label_rows=['split','join'],label_columns=['supervised','correct_local','correct_context'],data=data)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('panel',type=int,choices=(509,511,512));a=p.parse_args()
    (a.root/f'{a.panel}-trace.json').write_text(json.dumps(trace(a.root,a.panel),indent=2)+'\n')
