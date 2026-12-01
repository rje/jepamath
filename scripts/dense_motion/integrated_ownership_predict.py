"""Predict both endpoints of a single calibrated five-frame movie with retained motion cues."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from dense_motion.integrated_ownership_pack import observe_evidence
from dense_motion.integrated_ownership_fit import ARMS,predict_logits as retained_logits
from dense_motion.shared_ownership_fit import partition


def predict(root,clip,empty,keep,seed,banks=(612,614),arm='integrated'):
    if arm in ('hardest','mean'):
        from dense_motion.complete_unit_fit import predict_logits
    else:predict_logits=retained_logits
    answers=[]
    for pos,_,x,legacy,shared in observe_evidence(root.parent,clip,empty,keep,seed,banks):
        logits=predict_logits(root,banks,seed,arm,x,legacy,shared.astype(np.float16))
        group=partition(len(pos),logits)
        answers.append(dict(count=len(set(group)),region_groups=group.tolist(),row_column_centers=pos.tolist()))
    return answers


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('movie',type=Path)
    p.add_argument('--seed',choices=(0,1),required=True,type=int)
    p.add_argument('--trained-on',choices=(612,614),type=int,nargs='+',default=(612,614));p.add_argument('--arm',choices=(*ARMS,'hardest','mean'),default='integrated')
    a=p.parse_args();torch.set_num_threads(1)
    with np.load(a.movie) as z:print(json.dumps(predict(a.root,z['clip'],z['empty'],z['keep'],a.seed,a.trained_on,a.arm)))
