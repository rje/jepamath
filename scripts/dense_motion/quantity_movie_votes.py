"""Evaluate fixed temporal median counting against repeating each individual endpoint."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path
import numpy as np
from scipy.ndimage import center_of_mass,label
import torch

from dense_motion.quantity_density_exam import load_model,locate,tile_metrics,tray_accuracy
from dense_motion.quantity_flat_exam import decks
from dense_motion.quantity_flat_tiles import make
from dense_motion.quantity_range import prepare
from dense_motion.quantity_visual_code_score import project_units
from dense_motion.quantity_worked_exam import examine


@torch.inference_mode()
def readout(args):
    home,source,ident,tile=args;torch.set_num_threads(1)
    with np.load((source if tile else source/'films')/f'{ident}.npz') as z:
        keep=z['box'].repeat(8,0).repeat(8,1)&~z['hopper'];clips=z['clips']
        delta=abs(clips.astype('i2')-z['empty']).max(-1)*keep
    flat=delta.reshape(-1,128,128);inp=torch.tensor(flat.clip(0,48),dtype=torch.float32)[:,None]/48
    truth=[]
    for frame in flat:
        fg=frame>10;cc,n=label(fg,np.ones((3,3)))
        valid=[k for k in range(1,n+1) if (cc==k).sum()>=3]
        truth.append(np.array(center_of_mass(fg,cc,valid)))
    result=[]
    for arm,root,name in [('context','quantity-context-density','context'),('old','quantity-mixed-density','mixed')]:
        data=[]
        for seed in range(2):
            net=load_model(home/root,name,seed)
            out=torch.cat([net(x).square() for x in inp.split(8)])[:,0].numpy()
            data.append([locate(h,t) for h,t in zip(out,truth)])
        result.append(np.stack(data,axis=1).reshape(len(clips)//2,2,5,2,3))
    return np.array(result),np.sum(delta > 10,axis=(-1,-2)).reshape(len(clips)//2,2,5)


def score(home,tile_source,tray_source,reference,bank,tag):
    root=home/'quantity-movie-votes';dest=root/tag;dest.mkdir(parents=True,exist_ok=True)
    d={'tile':{},'tray':{}};operation=None
    for source,tile in ((tile_source,True),(tray_source,False)):
        ids=np.array(json.loads((source/'admission.json').read_text())['selected'])
        with ProcessPoolExecutor(4) as pool:rows=list(pool.map(readout,[(home,source,i,tile) for i in ids]))
        loc=np.stack([r[0] for r in rows]);area=np.stack([r[1] for r in rows])[:,:,:,[0,4]]
        raw=loc[:,0,...,1];old=loc[:,1,...,1]
        endpoints=raw[:,:,:,[0,4]];med=np.repeat(np.median(raw,axis=3,keepdims=True),2,axis=3)
        truth=(2 if tile else 4)+np.arange(raw.shape[1])[None,:,None,None,None]
        q=d['tile' if tile else 'tray']
        q['varying_fraction']=(np.ptp(raw,axis=3)>0).mean((0,1,2)).tolist()
        q['endpoint_errors']=(endpoints!=truth).sum((0,1,2,3)).tolist()
        q['corrected']=((endpoints!=truth)&(med==truth)).sum((0,1,2,3)).tolist()
        q['spoiled']=((endpoints==truth)&(med!=truth)).sum((0,1,2,3)).tolist()
        np.savez_compressed(dest/('tile-frames.npz' if tile else 'tray-frames.npz'),ids=ids,localization=loc,area=area)
        for name,v in [('median',med),('single',endpoints),('prior_single',old[:,:,:,[0,4]])]:
            if tile:q[name]=tile_metrics(v,area,ids,bank)
            else:q[name]=tray_accuracy(v,ids).tolist()
        if tile:
            r=loc[:,0].reshape(4,6,-1,2,3).sum((1,2))
            q['location_f1']=(2*r[...,0]/(r[...,1]+r[...,2])).tolist()
            operation=(med,area,ids)
        else:
            old_unit=[]
            for i in ids:
                with np.load(reference/'features'/f'{i}.npz') as z:old_unit.append(z['emb'][...,0])
            q['original_tray']=tray_accuracy(np.stack(old_unit).reshape(med.shape),ids).tolist()
    m=d['tile']['median'];t=np.array(d['tray']['median'])
    checks=dict(retrieval=np.min(m['accuracy'])>=.80,unseen=np.min(np.array(m['by_palette'])[[1,3]])>=.80,
                area=np.min(m['area_disagreement'])>=.75,coverage=np.min(m['coverage'])>=8,
                localization=np.min(d['tile']['location_f1'])>=.90,
                retention=t.min()>=.80 and np.min(t-np.array(d['tray']['original_tray']))>=-.050000001,
                gain_on_seven=np.all(t[-1]-np.array(d['tray']['prior_single'])[-1]>=[.1,.05]))
    d.update(qualified=all(checks.values()),checks={k:bool(x) for k,x in checks.items()})
    (dest/'decision.json').write_text(json.dumps(d,indent=2)+'\n');print(tag,d['qualified'],d['checks'],flush=True)
    if d['qualified'] and tag=='independent':
        v,area,ids=operation;mem,_,order,cells=decks(v,area,ids,bank)
        quad=np.array([x for x in permutations(range(len(mem)),4) if len(set(cells[list(x)]))==4])
        ordered=mem[np.arange(len(mem))[:,None],order]
        examine(home,bank,data=(quad,[ordered[quad[:,r]] for r in range(4)]),dest=dest/'operation')
    return d['qualified']


def run(home):
    if not score(home,home/'quantity-flat-772',home/'quantity-ending-confirm',home/'quantity-ending-calibration/independent/perception',772,'development'):return
    source=home/'quantity-density-tiles-794';source.mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as pool:rows=list(pool.map(make,[(source,794,c,k) for c in range(4) for k in range(8)]))
    ids=[i for c in range(4) for i in [r for r in rows[8*c:8*c+8] if r][:6]]
    (source/'admission.json').write_text(json.dumps(dict(qualified=len(ids)==24,selected=ids))+'\n')
    tray=home/'quantity-density-tray-796';prepare(tray,796);a=json.loads((tray/'admission.json').read_text())
    if len(ids)!=24 or not a['qualified']:return
    ref=tray/'perception';project_units(home,tray,a,ref)
    score(home,source,tray,ref,794,'independent')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);run(p.parse_args().home.resolve())
