"""Test the separation visible in native ordinary tracks against outcomes of real lifts."""
import argparse,gzip,json,pickle
from pathlib import Path
import numpy as np
import torch
from dense_motion.motion_evidence_held import load,BindingModel,batch_scores,components
from dense_motion.connector_coat_data import label_graph


def spread(x):
    x=x[:,:5,:2]
    dist=32*np.linalg.norm(x[:,:,0,:2]-x[:,:,1,:2],axis=-1)
    valid=(x[:,:,:,2]>0).all(2)
    secure=valid.sum(1)>=3
    value=np.zeros(len(x))
    value[secure]=(np.where(valid,dist,-np.inf).max(1)-np.where(valid,dist,np.inf).min(1))[secure]
    return value,secure


@torch.inference_mode()
def trace(root):
    home=root.parent
    info,systems,conf={}, {}, {}
    for s in (0,1):
        with np.load(home/'motion-evidence-496/upload'/f'{s}.npz') as z:
            both=z['x'];y=z['y']
            val,ok=spread(both.reshape(-1,9,4,3));val=val.reshape(-1,2,2);ok=ok.reshape(-1,2,2)
            pos=np.broadcast_to((y[:,None,None]==1)&(np.arange(2)[None,:,None]==1),val.shape)
            threshold=float(np.quantile(val[~pos&ok],.95,method='higher'))
            info[s]=dict(threshold_px=threshold,positive=float((val[pos]>threshold).mean()),silent=float((val[~pos]>threshold).mean()),valid=float(ok.mean()))
        model=load(BindingModel('raw'),home/'motion-evidence-496/results'/f'{s}-evidence-8000.pt')
        layouts=[]
        for file in sorted((home/'motion-evidence-497').glob('497*.pkl.gz')):
            with gzip.open(file,'rb') as f:
                rr=[a for a in pickle.load(f) if a[2]==s]
            prob=batch_scores(model,np.concatenate([a[7] for a in rr]))
            offset=0
            per={}
            for r,q,_,d,w,k,pair,x,app,y,anchor,ov,area,tr in rr:
                val,ok=spread(x)
                ordinary=prob[offset:offset+len(x)]>=.5
                offset+=len(x)
                large=val>threshold
                known=np.isfinite(y)
                for i,(name,veto) in enumerate((('network',ordinary),('range',large),('both',ordinary&large))):
                    ck=f'{s}_{r}_{q}_{d}_{name}'
                    stat=conf.setdefault(ck,np.zeros(6,int))
                    stat+=np.array([len(x),ok.sum(),(known&(y==0)).sum(),(known&(y==0)&veto).sum(),(known&(y==1)).sum(),(known&(y==1)&veto).sum()])
                for name,join in [('appearance',app<.5),('network',(app<.5)&~ordinary),('range',(app<.5)&~large),('both',(app<.5)&~(large&ordinary)),('physical_veto',(app<.5)&~(y==1)),('removal',y==0)]:
                    count=components(k,pair[join])[0]
                    hit=(tr>=0).all() and count==len(set(tr)) and label_graph(k,pair,join,anchor,ov,area,tr)
                    per.setdefault(f'{s}_{r}_{q}_{name}',[]).append(hit)
            assert offset==len(prob)
            layouts.append({k:all(v) for k,v in per.items()})
        assert len(layouts)==64
        for key in layouts[0]:
            systems[key]=sum(int(layout[key]) for layout in layouts)
    previous=json.loads((home/'motion-evidence-497/final.json').read_text())['systems']
    for s,r,q in np.ndindex(2,3,2):
        for a,b in [('network','evidence'),('appearance','appearance'),('removal','removal')]:
            assert systems[f'{s}_{r}_{q}_{a}']==round(64*previous[f'{s}_{r}_{q}_{b}']['joint'][0])
    gates={a:all(systems[f'{s}_0_1_{a}']>=systems[f'{s}_0_1_appearance']-.05*64 and
                 all(systems[f'{s}_1_{q}_{a}']>=systems[f'{s}_1_{q}_network']+.10*64 for q in (0,1)) for s in (0,1))
           for a in ('range','both')}
    (root/'final.json').write_text(json.dumps(dict(training=info,layouts=systems,gates=gates,
        pair_fields=['total','measurable','same','same_vetoed','separate','separate_vetoed'],
        pairs={k:v.tolist() for k,v in conf.items()}),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    trace(p.parse_args().root)
