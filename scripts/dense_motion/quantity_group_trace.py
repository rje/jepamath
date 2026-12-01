"""Attribute eight-piece grouping failures to track extraction or learned pair decisions."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import label,center_of_mass
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from dense_motion.quantity_density_exam import load_model
from dense_motion.quantity_group_exam import partition,reader,logits
from dense_motion.quantity_group_lessons import tracks_from_maps


def component_tracks(frames,empty):
    points=[]
    for frame in frames:
        mask=abs(frame.astype('i2')-empty).max(-1)>10;cc,n=label(mask,np.ones((3,3)))
        pts=np.array(center_of_mass(mask,cc,range(1,n+1)))
        if points:
            _,o=linear_sum_assignment(cdist(points[-1],pts));pts=pts[o]
        points.append(pts)
    return np.stack(points,axis=1)


@torch.inference_mode()
def run(home):
    torch.set_num_threads(1);root=home/'quantity-group-lessons';stage=root/'development'
    decision=json.loads((stage/'decision.json').read_text())
    if decision['qualified']:return
    ids=decision['layouts'];summary=np.zeros((24,2,2,2,2,2),bool)
    missing=np.zeros((2,2,2),int);errors={}
    for k,i in enumerate(ids):
        with np.load(stage/'movies'/f'{i}.npz') as z:
            for t,n in enumerate((6,8)):
                clips=z[f'movie{n}'];target=z[f'truth{n}'];pos=z[f'positions{n}'];empty=z['empty']
                x=abs(clips.astype('i2')-empty).max(-1).clip(0,48).astype('f')/48
                for seed in range(2):
                    heat=load_model(home/'quantity-context-density','context',seed)(torch.tensor(x.reshape(-1,1,128,128))).square()[:,0].numpy().reshape(2,5,128,128)
                    for arm in range(2):
                        for j,paths in enumerate((tracks_from_maps(heat[arm]),component_tracks(clips[arm],empty))):
                            if paths is None or len(paths)!=n:
                                if j==0:missing[t,seed,arm]+=1
                                continue
                            d=cdist(paths[:,0],pos);a,b=linear_sum_assignment(d)
                            if d[a,b].max()>3:continue
                            expected=target[arm,b]
                            for m,name in enumerate(('observed','displacement')):
                                p=partition(root,paths,seed,name)
                                summary[k,t,seed,arm,j,m]=np.array_equal(p[:,None]==p,expected[:,None]==expected)
                            if t==1:
                                left,right=np.triu_indices(n,1);rel=paths-paths[:,:1]
                                prob=logits(reader(root,seed,'observed'),torch.tensor(np.stack([rel[left],rel[right]],axis=1),dtype=torch.float32)).numpy()
                                actual=expected[left]==expected[right]
                                stats=errors.setdefault(str((seed,arm,j)),np.zeros(4,dtype=int))
                                stats+=[np.sum((prob>=0)&~actual),np.sum((prob<0)&actual),np.sum(~actual),np.sum(actual)]
    joint=summary.all(axis=3)
    d=dict(axes='total six/eight, seed, track source (detected/visible components), method (learned/supplied displacement)',
           joint=joint.mean(0).tolist(),by_palette=joint.reshape(4,6,2,2,2,2).mean(1).tolist(),
           missing=missing.tolist(),pairs_eight={k:v.tolist() for k,v in errors.items()},
           pair_axes='keys seed, arrangement (two/four), track source; values false links, missed links, true negatives, true positives')
    (stage/'trace.json').write_text(json.dumps(d,indent=2)+'\n')
    print('eight learned',np.array(d['joint'])[1,:,:,0],errors,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);run(p.parse_args().home.resolve())
