"""Evaluate lesson effects against both controls and the frozen reader's previous skills."""
import argparse
from pathlib import Path
from itertools import product
import json
import numpy as np
import torch
from dense_motion.direction_curriculum_score import read_clips,batch_scores,tally
from dense_motion.assembly_lesson_fit import BindingModel,LESSONS
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe


def score(root):
    home=root.parent
    panels=[root/'held'/size for size in ('small','large')]
    p=[np.load(folder/'lesson-radius-16-layouts.npz') for folder in panels]
    scale=json.loads((root/'held/lesson-radius-16-scale-results.json').read_text())
    detail=[json.loads((folder/'lesson-radius-16-results.json').read_text()) for folder in panels]
    legacy=np.load(home/'binding-curves/layouts.npz')
    truth=np.array([1,2,2,3])
    effects={};gates={};archives={}
    for s in (0,1):
        for i,size in enumerate(('small','large')):
            rd=draws(4,16,422683)
            k=f'assembly_{s}_observed_graph'
            observed=(p[i][k]==truth).all(1)
            gates[f'{s}_{size}_counts']=detail[i]['gates'][k]
            for arm in ('legacy','shuffled'):
                control=(p[i][f'assembly_{s}_{arm}_graph']==truth).all(1)
                effect=effects[f'{s}_{size}_over_{arm}']=describe(observed.astype(float)-control,rd)
                gates[f'{s}_{size}_over_{arm}']=bool(effect[0]>=.10 and effect[1]>0)
        gates[f'{s}_scale']=scale['methods'][f'assembly_{s}_observed_graph']['invariant']
        rd=draws(4,16,410683)
        for condition in ('close','distant'):
            for policy in ('graph','greedy'):
                prefix=f'crowded_{condition}_{s}_'
                obs=(p[0][prefix+'observed_'+policy]==truth+1).all(1)
                ctl=(p[0][prefix+'legacy_'+policy]==truth+1).all(1)
                k=f'{s}_retention_{condition}_{policy}'
                effects[k]=describe(obs.astype(float)-ctl,rd)
                if policy=='graph':gates[k]=bool(effects[k][0]>=-.05)
        for arm in LESSONS:
            net=BindingModel('raw').eval()
            net.load_state_dict(torch.load(root/'results'/f'{s}-{arm}.pt',map_location='cpu',weights_only=True))
            for mode,n in product(('outward','inward','opposed'),(2,3)):
                ids,blocks,x=read_clips(home/'binding-curves/held'/mode,False,s,n,417)
                np.testing.assert_array_equal(ids,legacy['ids_417'])
                y=n+np.array(list(product((0,1),repeat=n))).sum(1)
                pred=tally(batch_scores(net,x),blocks,n)
                k=f'{s}_{arm}_{mode}_{n}';archives[k]=pred
                before=(legacy[f'{s}_raw_100000_{mode}_{n}']==y).all(1)
                effects[k]=describe((pred==y).all(1).astype(float)-before,draws(4,16,417683))
                if arm=='observed':gates[k]=bool(effects[k][0]>=-.05)
    np.savez_compressed(root/'retention-layouts.npz',**archives)
    (root/'summary.json').write_text(json.dumps(dict(effects=effects,gates=gates),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);score(p.parse_args().root)
