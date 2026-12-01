"""Interpret the scalar action law implicit in the exact-code positive control."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_operator_fit import AffineUpdate


@torch.inference_mode()
def run(root):
    torch.set_num_threads(1)
    query=torch.arange(3,7,dtype=torch.float32)[:,None].repeat(1,32)
    predicted=np.empty((2,4,2,4));coefficient=np.empty((2,4,2,2))
    for seed in (0,1):
        model=AffineUpdate().eval()
        model.load_state_dict(torch.load(root/'results'/f'{seed}-proper.pt',weights_only=True,map_location='cpu'))
        for i,start in enumerate((3,4,5,6)):
            a=torch.full_like(query,float(start))
            for j,delta in enumerate((-1,1)):
                p=model(a,a+delta,query).double().numpy()
                mean=p.mean(1)
                slope=(mean[3]-mean[0])/3;intercept=mean[0]-3*slope
                np.testing.assert_allclose(mean,slope*np.arange(3,7)+intercept,rtol=1e-5,atol=1e-5)
                # Check that the mean really gives identical nearest among each code.
                cards=np.arange(4,8)
                direct=((p[:,None]-cards[None,:,None])**2).mean(-1)
                np.testing.assert_array_equal(direct.argmin(1),abs(mean[:,None]-cards).argmin(1))
                predicted[seed,i,j]=mean;coefficient[seed,i,j]=[slope,intercept]
    (root/'action-laws.json').write_text(json.dumps(dict(predicted=predicted.tolist(),laws=coefficient.tolist(),
        axes='seed, demonstrated start 3 through 6, departure/arrival, query 3 through 6 (predicted) or slope/intercept (laws)'),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    run(p.parse_args().root.resolve())
