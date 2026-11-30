"""Score point detectors against filmed removals on fresh assemblies and archived six-cap scenes."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from dense_motion.repaint_center_fit import model,ARMS,END
from dense_motion.model import DenseMotion
from dense_motion.evaluate import partition
from dense_motion.covered_memory_score import describe,draws
from instance_discovery.detect import peaks


def systems(root,s,fitted):
    native=DenseMotion().eval()
    native.load_state_dict(torch.load(root.parent/'close-pair-paint'/'results'/f'{s}-crossed-6000.pt',weights_only=True,map_location='cpu'))
    yield 'native',native
    if fitted:
        for arm in ARMS:
            for step in (500,END):
                net=model().eval()
                net.load_state_dict(torch.load(root/'results'/f'{s}-{arm}-{step}.pt',weights_only=True,map_location='cpu'))
                yield f'{arm}-{step}',net


def counts(points,truth,radius):
    if len(truth) and len(points):
        d=cdist(points,truth);a,b=linear_sum_assignment(np.where(d<=radius,d,1000.))
        hits=int((d[a,b]<=radius).sum())
    else:hits=0
    return hits,len(points)-hits


@torch.inference_mode()
def observe(net,native,pics,empty,keep):
    pts=[]
    for lo in range(0,len(pics),32):
        ims=pics[lo:lo+32];out=net(torch.from_numpy(ims)).float()
        if native:
            for i,logits in enumerate(out.numpy(),lo):
                ms=partition(logits,keep[i])[0]
                delta=abs(pics[i].astype(np.int16)-empty[i]).max(-1)>10
                ms=ms[(ms&delta).sum((1,2))>=.5*ms.sum((1,2))]
                pts.append(np.array([np.argwhere(m).mean(0) for m in ms]).reshape(-1,2))
        else:
            for i,prob in enumerate(out[:,0].sigmoid().numpy(),lo):
                pts.append(peaks(prob,keep[i],.50)[:,::-1])
    return pts


def cell(root,c,s,fitted):
    folder=root/'score';folder.mkdir(exist_ok=True)
    z=np.load(root/'held'/f'{c}.npz');ids=z['ids']
    assert len(set(ids))==16 and (ids//1000000==477).all()
    old=np.load(root.parent/'close-pair-paint/held'/f'{c}.npz')
    rgb=z['rgb'].reshape(-1,128,128,3);truth=z['actual'].reshape(-1,5,2)
    panels=[(rgb,truth,np.repeat(z['empty'],24,0),np.repeat(z['keep'],24,0),2,(16,3,2,4,2)),
            (old['frames'].reshape(-1,128,128,3),old['truth'].reshape(-1,6,2),np.repeat(old['empty'],12,0),np.repeat(old['keep'],12,0),4,(16,6,2,2)),
            (z['empty'],[np.empty((0,2))]*16,z['empty'],z['keep'],2,(16,2))]
    ref=np.load(root.parent/'close-pair-paint/final-layouts.npz')
    results=dict(ids=ids,paints=old['paints'])
    for arm,net in systems(root,s,fitted):
        for kind,(im,t,e,k,rad,shape) in zip(('assembly','six','blank'),panels,strict=True):
            path=observe(net,arm=='native',im,e,k)
            rows=[counts(p,target[target[:,0]>=0],rad) for p,target in zip(path,t,strict=True)]
            arr=results[f'{kind}_{arm}']=np.array(rows).reshape(shape)
            if arm=='native' and kind=='six':
                for i,paint in enumerate(old['paints']):
                    np.testing.assert_array_equal(arr[:,i],ref[f'{s}_{paint}_crossed-6000'][c*16:(c+1)*16,:,:2])
            if c==s==0 and kind=='assembly':
                np.savez_compressed(folder/f'example-{arm}.npz',rgb=im[15],truth=t[15],points=path[15])
        print(c,s,arm,flush=True)
    np.savez_compressed(folder/f'{c}-{s}-{"final" if fitted else "base"}.npz',**results)


def summarize(root,fitted):
    tag='final' if fitted else 'base';rd=draws(4,16,477845)
    stats={};effects={};gates={};archive={}
    arms=['native']+([f'{a}-{j}' for a in ARMS for j in (500,END)] if fitted else [])
    for s in (0,1):
        files=[np.load(root/'score'/f'{c}-{s}-{tag}.npz') for c in range(4)]
        ids=np.concatenate([v['ids'] for v in files]);np.testing.assert_array_equal(archive.setdefault('ids',ids),ids)
        for arm in arms:
            a,h,b=[np.concatenate([v[f'{k}_{arm}'] for v in files]) for k in ('assembly','six','blank')]
            for i,n in enumerate((3,4,5)):
                for q in (0,1):
                    hits,extra=a[:,i,q].transpose(2,0,1)
                    complete=((hits==n)&(extra==0)).all(1)
                    key=f'{s}_{arm}_{n}_{q}';archive[key]=complete
                    stats[key]=dict(complete=describe(complete,rd),recall=describe(hits.mean(1)/n,rd),extra=describe(extra.mean(1),rd),
                                    camera=[float(v.mean()) for v in np.split(complete,4)])
            for q in (0,1):
                key=f'{s}_{arm}_primary_{q}'
                joint=archive[key]=(archive[f'{s}_{arm}_3_{q}'].astype(float)+archive[f'{s}_{arm}_4_{q}'])/2
                stats[key]=describe(joint,rd)
                if arm=='varied-2000':
                    effects[key]=describe(joint-archive[f'{s}_tray-2000_primary_{q}'],rd)
            for i,paint in enumerate(files[0]['paints']):
                exact=((h[:,i,:,0]==6)&(h[:,i,:,1]==0)).all(1)
                key=f'{s}_{arm}_six_{paint}';archive[key]=exact;stats[key]=describe(exact,rd)
            stats[f'{s}_{arm}_blank_clean']=describe(b[:,1]==0,rd)
        if fitted:
            p=f'{s}_varied-2000_primary_'
            gates[s]=dict(primary=bool(stats[p+'1'][0]>=.75 and effects[p+'1'][0]>=.10 and effects[p+'1'][1]>0 and effects[p+'0'][0]>=-.05),
                          five=bool(min(stats[f'{s}_varied-2000_5_{q}']['complete'][0] for q in (0,1))>=.75))
    np.savez_compressed(root/f'{tag}-layouts.npz',**archive)
    (root/f'{tag}.json').write_text(json.dumps(dict(systems=stats,effects=effects,gates=gates),indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);parser.add_argument('--cell',type=int);parser.add_argument('--seed',type=int);parser.add_argument('--fitted',action='store_true')
    args=parser.parse_args()
    if args.cell is None:summarize(args.root,args.fitted)
    else:cell(args.root,args.cell,args.seed,args.fitted)
