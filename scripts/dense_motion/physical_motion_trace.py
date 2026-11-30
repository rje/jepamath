"""Trace misses against independently observed individual cap footprints and their rigid twins."""
import argparse,gzip,json,pickle
from pathlib import Path
import numpy as np
from dense_motion.cap_surface_flow import cache,calibrate,read,components,label_graph


def coords(caps):
    return np.array([[np.argwhere(m).mean(0) for m in frame] for frame in caps])


def reference(caps,ms,pairs,twin):
    pair=np.asarray(pairs,int).reshape(-1,2)
    ov=(ms[:,None]&caps[0]).sum((2,3))
    match=(ov*2>=ms.sum((1,2))[:,None]) & (ov*2>=caps[0].sum((1,2)))
    match &= (match.sum(0)==1)[None,:] & (match.sum(1)==1)[:,None]
    owner=np.where(match.any(1),match.argmax(1),-1)[pair]
    good=(owner>=0).all(1)&(owner[:,0]!=owner[:,1])
    a,b=owner.T
    pos=coords(caps)
    vec=pos[:,a]-pos[:,b]
    distances=np.linalg.norm(vec,axis=2)
    values=np.ptp(distances,axis=0)
    effect=np.zeros((3,len(pair)))
    if twin is not None and len(pair):
        pt=coords(twin);rigid=pt[:,a]-pt[:,b];change=vec-rigid
        mag=np.linalg.norm(change,axis=2)
        unit=rigid/np.maximum(np.linalg.norm(rigid,axis=2,keepdims=True),1.e-8)
        along=(unit*change).sum(2);across=np.linalg.norm(change-along[:,:,None]*unit,axis=2)
        i=mag.argmax(0);j=np.arange(len(pair))
        effect=np.array([mag[i,j],abs(along[i,j]),across[i,j]])
    return values,good,effect,owner


def assess(root):
    thresholds=json.loads((root/'thresholds.json').read_text())
    prev=json.loads((root.parent/'cap-surface-flow/final.json').read_text())['layouts']
    lookup={tuple(a[:6]):a[7:] for a in read(root,497)}
    scores={};pair_stats={}
    for file in sorted((root.parent/'motion-evidence-497').glob('497*.pkl.gz')):
        ident=int(file.name.split('.')[0]);per={}
        with gzip.open(file,'rb') as f:rr=pickle.load(f)
        for r,q,s,d,w,k,pair,x,app,y,anchor,ov,area,tr in rr:
            if r==2:continue
            v,ok,f,known,(mag,rad,tan),owned=lookup[ident,r,q,s,d,w]
            native=ok & (v>thresholds[f'{s}_0']['threshold'])
            physical=f>thresholds[f'{s}_1']['threshold']
            replace=np.where(known,physical,native)
            for name,decision in [('centroid',native),('replacement',replace)]:
                join=(app<.5)&~decision
                count=components(k,pair[join])[0]
                per.setdefault(f'{s}_{r}_{q}_{name}',[]).append((tr>=0).all() and count==len(set(tr)) and label_graph(k,pair,join,anchor,ov,area,tr))
            st=pair_stats.setdefault(f'{s}_{r}_{q}_{d}',np.zeros(10,int))
            candidate=(y==1)&~native
            verified=candidate&known&(tr[owned[:,0]]>=0)&(tr[owned[:,1]]>=0)&(tr[owned[:,0]]!=tr[owned[:,1]])
            st += np.array([len(x),known.sum(),candidate.sum(),(candidate&~known).sum(),verified.sum(),(verified&physical).sum(),
                            (verified&(mag<.75)).sum(),(verified&(mag>=.75)&(tan>rad)).sum(),(verified&(mag>=.75)&(rad>=tan)).sum(),
                            (verified&~physical&(mag>=.75)).sum()])
        for key,v in per.items():scores.setdefault(key,[]).append(all(v))
    score={k:int(sum(v)) for k,v in scores.items()}
    for s,r,q in np.ndindex(2,2,2):assert score[f'{s}_{r}_{q}_centroid']==prev[f'{s}_{r}_{q}_centroid']
    passed=all(score[f'{s}_1_1_replacement']-score[f'{s}_1_1_centroid']>=.10*64 for s in (0,1))
    (root/'final.json').write_text(json.dumps(dict(layouts=score,localization_lesson=passed,
         fields=['pairs','matched','native_missed','unmapped_misses','verified_misses','footprint_rescued','below_twin_threshold','predominantly_tangential','predominantly_radial','clear_twin_but_below_footprint_threshold'],
         pairs={k:v.tolist() for k,v in pair_stats.items()}),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--panel',type=int,choices=(495,497));p.add_argument('--cell',type=int)
    a=p.parse_args()
    if a.cell is not None:cache(a.root,a.cell,a.panel,reference=reference)
    elif a.panel==495:calibrate(a.root)
    else:assess(a.root)
