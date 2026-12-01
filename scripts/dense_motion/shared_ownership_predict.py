"""Group detected regions using one RGB movie and its empty-tray calibration."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from dense_motion.repaint_folded_predict import observe
from dense_motion.shared_ownership_features import features
from dense_motion.shared_ownership_fit import ARMS,logits,partition


@torch.inference_mode()
def predict(root,clip,empty,keep,seed,banks=(612,614),arm='mixed_movie'):
    pos,_,_=observe(root.parent,clip,empty,keep,seed);answers=[]
    for d in (1,-1):
        centers=pos[::d]
        _,x=features(clip[::d],empty,keep,centers)
        group=partition(len(centers[0]),logits(root,banks,seed,arm,x.astype(np.float16)))
        answers.append(dict(count=len(set(group)),region_groups=group.tolist(),row_column_centers=centers[0].tolist()))
    return answers


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('movie',type=Path)
    p.add_argument('--seed',choices=(0,1),required=True,type=int)
    p.add_argument('--trained-on',choices=(612,614),type=int,nargs='+',default=(612,614))
    p.add_argument('--arm',choices=ARMS,default='mixed_movie')
    a=p.parse_args();torch.set_num_threads(1)
    with np.load(a.movie) as z:
        print(json.dumps(predict(a.root,z['clip'],z['empty'],z['keep'],a.seed,a.trained_on,a.arm)))
