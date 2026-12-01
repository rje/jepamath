"""Evaluate source-only class prototypes using frozen V-JEPA 2 and random controls."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F


def build(seed, weights):
    from src.models.vision_transformer import vit_large
    torch.manual_seed(seed)
    encoder = vit_large(img_size=(256,256), num_frames=64, patch_size=16, tubelet_size=2,
                        use_sdpa=True, use_SiLU=False, wide_SiLU=True, uniform_power=False,
                        use_rope=True)
    if weights is not None:
        encoder.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    return encoder.eval()


@torch.inference_mode()
def features(encoder, x, device):
    images = torch.as_tensor(x, device=device).permute(0,3,1,2).float()/255
    images = F.interpolate(images, size=(256,256), mode='bilinear', align_corners=False, antialias=True)
    mean = images.new_tensor([.485,.456,.406]).view(1,3,1,1)
    std = images.new_tensor([.229,.224,.225]).view(1,3,1,1)
    clip = ((images-mean)/std).unsqueeze(2).expand(-1,-1,16,-1,-1)
    with torch.autocast('cuda', dtype=torch.float16, enabled=device=='cuda'):
        z = encoder(clip)
    assert z.shape==(len(x),8*16*16,1024)
    z = z.float().reshape(len(x),8,2,8,2,8,1024).mean((1,3,5)).flatten(1)
    return F.normalize(z).cpu()


def readout(z, ids, labels):
    centers = torch.stack([z[ids[labels==y]].mean(0) for y in (0,1)])
    scores = z @ F.normalize(centers).T
    return (scores[:,1]-scores[:,0]).tolist()


def run(data, out, code, weights_file=None):
    sys.path.insert(0,str(code.resolve()))
    a=np.load(data/'images.npz')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    assert device=='cuda', 'A cloud GPU is required for this frozen-encoder comparison'
    out.mkdir(parents=True,exist_ok=True)
    result={}
    step=0
    for name,seed,weights in [('pretrained',0,weights_file or data/'context-half.pt'),('random0',0,None),('random1',1,None)]:
        encoder=build(seed,weights).to(device)
        for column,view in enumerate(['full','rim']):
            rgb=a['x'][:,column]
            vectors=[]
            for lo in range(0,len(rgb),2):
                vectors.append(features(encoder,rgb[lo:lo+2],device))
                step+=1
                if step%8==0:print('operator_step',step,flush=True)
            z=torch.cat(vectors)
            labels=a['labels']
            for suffix,grades in [('aligned',labels),('shuffle',np.random.default_rng(71).permutation(labels))]:
                result[f'{name}-{view}-{suffix}']=readout(z,a['source'],grades)
        del encoder
    (out/'scores.json').write_text(json.dumps(result)+'\n')
    print('operator_step',step,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--code',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path)
    a=p.parse_args()
    run(a.data,a.out,a.code,a.weights)
