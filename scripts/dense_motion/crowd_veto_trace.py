"""Isolate the appearance and motion limits of full grouping on the held crowded family."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from dense_motion.crowded_pair_transfer import predict
from dense_motion.chain_length_score import BindingModel,batch_scores,describe,draws,model,patch_scores,read


def trace(root):
    rd=draws(4,16,444931);result={};fractions={}
    for s in (0,1):
        b=read(root/'held',s)
        w=torch.load(root.parent/'turn-nudge/results'/f'{s}-both.pt',map_location='cpu',weights_only=True)
        m=BindingModel('raw').eval();m.load_state_dict(w['motion']);a=model().eval();a.load_state_dict(w['appearance'])
        motion=batch_scores(m,b['x']);image=patch_scores(a,b['patch'],'full');y=b['y'];known=np.isfinite(y)
        ideal=np.where(known,y,1.)
        for label,mask in [('bound',known&(y==0)),('separate',known&(y==1))]:
            fractions[f'{s}_{label}']=dict(n=int(mask.sum()),allowed_by_image=float((image[mask]<.5).mean()),allowed_by_motion=float((motion[mask]<.5).mean()))
        for tag,mo,im in [('full',motion,image),('ideal_motion',ideal,image),('ideal_image',motion,ideal),('both_ideal',ideal,ideal)]:
            d=predict(b,mo,im)
            for mode,n in product(range(3),(2,3)):
                p=d[mode,n,'full'];truth=n+np.array(list(product((0,1),repeat=n))).sum(1);hit=p==truth
                result[f'{s}_{mode}_{n}_{tag}']={'joint':describe(hit.all(1),rd),'direct':describe(hit.mean(1),rd)}
    (root/'repair.json').write_text(json.dumps(dict(groups=result,pairs=fractions),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);trace(p.parse_args().root)
