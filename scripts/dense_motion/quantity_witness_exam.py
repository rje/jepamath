"""Score localized activity on single movies and independently presented ending pictures."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from scipy import ndimage
import torch
from dense_motion.quantity_witness_fit import LocalEvidence
from dense_motion.quantity_witness_inputs import changed,features

METHODS=('paired0','paired1','shuffled0','shuffled1','all_changed')
MODELS={}
STRUCTURE=np.ones((3,3),dtype=bool)


def init(checkpoints):
    torch.set_num_threads(1)
    for name in METHODS[:-1]:
        m=torch.nn.ModuleDict({key:LocalEvidence() for key in ('flight','ending')})
        m.load_state_dict(torch.load(checkpoints/f'{name}.pt',weights_only=True,map_location='cpu')['weights'])
        MODELS[name]=m.eval()


def runs(activity):
    visible=activity>=2
    keep=visible.copy()
    keep[1:-1] |= visible[:-2] & visible[2:]
    labels,n=ndimage.label(keep)
    good=np.flatnonzero(np.bincount(labels,minlength=n+1)[1:]>=2)+1
    return [float(activity[labels==label].sum()) for label in good]


def pieces(mask):
    labels,n=ndimage.label(mask,structure=STRUCTURE)
    sizes=np.bincount(labels.ravel(),minlength=n+1)[1:]
    return sizes[sizes>=2].tolist()


@torch.inference_mode()
def read_images(frames,first,roi,kind):
    # Classify candidate pixels in batches. Frames and methods retain their
    # own pixel masks. No other history or ending enters these features.
    active=changed(frames,first,4)&roi
    frame,y,x=np.nonzero(active)
    outputs=[[] for _ in METHODS]
    if len(y):
        entries=[]
        for j in range(len(frames)):
            take=frame==j
            if take.any():entries.append(features(frames[j],first,y[take],x[take]))
        xs=torch.from_numpy(np.concatenate(entries))
        for method,name in enumerate(METHODS[:-1]):
            outputs[method]=torch.cat([MODELS[name][kind](part)>0 for part in xs.split(32768)]).numpy()
        outputs[-1]=np.ones(len(y),dtype=bool)
    counts=[];mass=[]
    for output in outputs:
        positive=np.asarray(output,dtype=bool)
        if kind=='flight':
            ts=np.bincount(frame[positive],minlength=len(frames))
            events=runs(ts)
            counts.append(len(events));mass.append(sum(events))
        else:
            masks=np.zeros(active.shape,dtype=bool)
            masks[frame[positive],y[positive],x[positive]]=True
            elements=[pieces(mask) for mask in masks]
            counts.append([len(v) for v in elements]);mass.append([sum(v) for v in elements])
    return np.array(counts),np.array(mass)


def layout(task):
    source,row=task
    path=source/row['file']
    if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:
        raise ValueError('Movie identity changed')
    with np.load(path) as z:
        q=z['queries'];g=z['alternatives'].reshape(4,4,4,128,128,3)
        box=z['box'].repeat(8,0).repeat(8,1)&~z['hopper'];air=~(box|z['hopper'])
    numbers=np.zeros((5,3,4));mass=np.zeros_like(numbers)
    e=np.zeros((5,4,4));ea=np.zeros_like(e)
    for s in range(3):
        for h in range(4):
            numbers[:,s,h],mass[:,s,h]=read_images(q[s,h,:51],q[s,h,0],air,'flight')
    for h in range(4):
        e[:,h],ea[:,h]=read_images(g[h,:,-1],q[1,0,0],box,'ending')
    return numbers,mass,e,ea


def calibration(task):
    source,row=task
    with np.load(source/row['file']) as z:
        q=z['queries'];g=z['alternatives'].reshape(4,4,4,128,128,3)
        box=z['box'].repeat(8,0).repeat(8,1)&~z['hopper'];air=~(box|z['hopper'])
    transit=[];settled=[]
    for size in q:
        for observed in size:
            diff=changed(observed[:51],size[0,:51],12)&air
            transit.extend(runs(diff.sum((-1,-2))))
    for scenes in g:
        for j,frames in enumerate(scenes):
            settled.extend(pieces(changed(frames[-1],g[0,j,-1],12)&box))
    return transit,settled


def run(study,source,workers,weights=None,calibration_file=None):
    m=json.loads((source/'manifest.json').read_text())
    dev=[row for row in m if row['file'].startswith('development/')]
    cal=[r for c in range(4) for r in [v for v in m if v['cell']==c and v['file'].startswith('train/')][:8]]
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(weights or study/'results',)) as p:
        if calibration_file is None:
            assert len(cal)==32
            samples=list(p.map(calibration,[(source,r) for r in cal]))
            scales=np.array([np.median(np.concatenate(items)) for items in zip(*samples)])
        else:
            with np.load(calibration_file) as original:
                scales=original['scales']
        assert np.all(scales>0)
        out=[]
        for i,values in enumerate(p.map(layout,[(source,r) for r in dev])):
            out.append(values)
            if (i+1)%8==0:print('evaluated',i+1,flush=True)
    numbers,mass,endings,areas=map(np.array,zip(*out))
    np.savez_compressed(study/'detections.npz',ids=[r['seed'] for r in dev],counts=numbers,mass=mass,endings=endings,areas=areas,scales=scales)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);p.add_argument('source',type=Path);p.add_argument('--workers',type=int,default=6)
    p.add_argument('--weights',type=Path);p.add_argument('--calibration-file',type=Path)
    a=p.parse_args();run(a.study,a.source,a.workers,a.weights,a.calibration_file)
