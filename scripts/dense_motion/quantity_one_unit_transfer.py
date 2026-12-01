"""Learn one shared visual unit from isolated arrivals and extrapolate without two-object labels."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

from dense_motion.quantity_sink_pretrained import build


@torch.inference_mode()
def tokens(net, block):
    x=torch.as_tensor(block,device='cuda').permute(0,3,1,2).float()/255
    x=F.interpolate(x,(256,256),mode='bilinear',align_corners=False,antialias=True)
    x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    with torch.autocast('cuda',dtype=torch.float16):
        z=net(x.unsqueeze(2).expand(-1,-1,16,-1,-1))
    assert z.shape==(len(x),8*256,1024)
    return z.float().reshape(len(x),8,256,1024).mean(1).cpu()


def fit_and_score(tokens, pairs):
    # Sum the spatial contributions with one shared weight and fix the empty-scene intercept at zero.
    global_features=tokens.sum(1).double()
    difference=global_features[pairs[:,1]]-global_features[pairs[:,0]]
    gram=difference @ difference.T
    penalty=.01*gram.diagonal().mean()
    coefficients=torch.linalg.solve(gram+penalty*torch.eye(len(pairs),dtype=gram.dtype),
                                    torch.ones(len(pairs),dtype=gram.dtype))
    weight=(difference.T @ coefficients).float()
    patches=tokens @ weight
    return patches, dict(penalty=float(penalty),source_increments=(difference @ weight.double()).tolist())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--code',required=True,type=Path)
    p.add_argument('--weights',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    sys.path.insert(0,str(a.code.resolve()))
    assert torch.cuda.is_available()
    bank=np.load(a.data/'unit.npz')
    arrays={};report={};step=0
    for name,seed,weights in [('pretrained',0,a.weights),('random0',0,None),('random1',1,None)]:
        net=build(seed,weights).cuda()
        blocks=[]
        for i in range(0,len(bank['x']),2):
            blocks.append(tokens(net,bank['x'][i:i+2]));step+=1
            if step%8==0:print('operator_step',step,flush=True)
        patches,report[name]=fit_and_score(torch.cat(blocks),bank['teaching'])
        arrays[name]=patches.numpy()
        del net,blocks
    a.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.out/'maps.npz',**arrays)
    (a.out/'fit.json').write_text(json.dumps(report,indent=2)+'\n')
    print('operator_step',step,flush=True)
