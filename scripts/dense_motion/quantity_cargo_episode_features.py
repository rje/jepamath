"""Summarize a frozen local detector's spatial evidence for a time-dependent readout."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import torch
from scipy import ndimage
from dense_motion.quantity_witness_inputs import changed,features
from dense_motion.quantity_witness_fit import LocalEvidence

NETS=[]
DIM=13
STRUCT=np.ones((3,3),dtype=bool)


def init(weights):
    torch.set_num_threads(1)
    for i in (0,1):
        net=LocalEvidence()
        state=torch.load(weights/f'paired{i}.pt',weights_only=True,map_location='cpu')['weights']
        net.load_state_dict({k.removeprefix('flight.'):v for k,v in state.items() if k.startswith('flight.')})
        NETS.append(net.eval())


def spatial(y,x,prob):
    # Empty frames use the same zero summary at any position in the movie.
    out=np.zeros(DIM,dtype=np.float32)
    if not len(prob):return out
    top=np.sort(prob)[::-1]
    out[:5]=[top[:k].sum()/k for k in (1,2,4,8,16)]
    out[5:8]=np.log1p([(prob>t).sum() for t in (.5,.85,.97)])
    img=np.zeros((128,128),dtype=np.float32);img[y,x]=prob
    for j,thr in enumerate((.5,.85)):
        labels,n=ndimage.label(img>thr,structure=STRUCT)
        areas=np.bincount(labels.ravel(),minlength=n+1)[1:]
        if n:
            out[8+j*2]=np.log1p(areas.max())
            out[9+j*2]=np.log1p((areas>=2).sum())
    out[12]=ndimage.maximum(ndimage.uniform_filter(img,size=3))
    return out


@torch.inference_mode()
def movie_features(clip,region):
    time,y,x=np.nonzero(changed(clip,clip[0],4)&region)
    out=np.zeros((2,len(clip),DIM),dtype=np.float32)
    if not len(y):return out
    slices=np.searchsorted(time,np.arange(len(clip)+1))
    xs=torch.from_numpy(np.concatenate([features(frame,clip[0],y[a:b],x[a:b])
                                        for frame,a,b in zip(clip,slices,slices[1:]) if b>a]))
    for i,net in enumerate(NETS):
        prob=torch.cat([net(part).sigmoid() for part in xs.split(32768)]).numpy()
        for t,(a,b) in enumerate(zip(slices,slices[1:])):
            out[i,t]=spatial(y[a:b],x[a:b],prob[a:b])
    return out


def extract(task):
    root,row,teach=task;path=root/row['file']
    if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('Movie changed')
    with np.load(path) as z:
        q=z['queries'][:,:,:51]
        air=~(z['box'].repeat(8,0).repeat(8,1)|z['hopper'])
    x=np.stack([[movie_features(movie,air) for movie in size] for size in q]).transpose(2,0,1,3,4)
    item=dict(seed=row['seed'],x=x)
    if teach:
        item['visible']=np.stack([[(changed(movie,size[0],12)&air).sum((-1,-2))>=2 for movie in size] for size in q])
    return item


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('weights',type=Path);p.add_argument('output',type=Path);p.add_argument('split',choices=['train','development'])
    a=p.parse_args();m=[row for row in json.loads((a.root/'manifest.json').read_text()) if row['file'].startswith(a.split+'/')]
    assert len(m)==len({r['seed'] for r in m})==64
    with ProcessPoolExecutor(max_workers=6,initializer=init,initargs=(a.weights,)) as pool:
        rows=list(pool.map(extract,[(a.root,r,a.split=='train') for r in m]))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,**{k:np.stack([row[k] for row in rows]) for k in rows[0]})
    print(a.split,len(rows),rows[0]['x'].shape,flush=True)
