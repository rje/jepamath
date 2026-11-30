"""Evaluate ordinary local image variation and exact learned counts on new held layouts."""
import argparse,gzip,json,pickle
from functools import partial
from pathlib import Path
import numpy as np
import torch
from dense_motion.gap_variation_data import networks,views
from dense_motion.gap_variation_fit import GapReader
from dense_motion.rotation_nudge_test import film as nudge
from dense_motion.marked_lift import render
from dense_motion.motion_evidence_held import (settings,coatings,load,Reject,painted_owners,center,components,BindingModel,batch_scores,bounds)
from dense_motion.connector_coat_data import label_graph
from dense_motion.motion_range_trace import spread


def film(ident,c,rank,n,paint,coat,edit=False,*,regime):
    if regime==0:return render(ident,c,rank,n,paint,coat,edit)
    return nudge(ident,c,rank,n,paint,coat,edit,strength=regime-1,turn=1)


@torch.inference_mode()
def collect(root,c,fold):
    nets=networks(root.parent)
    for rank in range(fold,16,2):
        n=3+(rank//4+c)%2;paint=settings(c+101,rank,n,True)
        for attempt in range(1000):
            ident=500000000+c*200000+rank*1000+attempt;coats=coatings(ident,c,rank,True)
            try:
                films={(r,q):film(ident,c,rank,n,paint,coats[q],regime=r) for r,q in np.ndindex(3,2)}
                break
            except Reject:continue
        else:raise RuntimeError((c,rank))
        records=[]
        for q in (0,1):np.testing.assert_array_equal(films[1,q]['movies'][:,0],films[2,q]['movies'][:,0])
        refs=np.array([[painted_owners(films[r,q],ident,c,rank,paint,coats[q],partial(film,regime=r)) for q in (0,1)] for r in range(3)])
        for r,q in np.ndindex(3,2):
            z=films[r,q]
            for s,d,w,k,pair,x,y,ms,caps,features,app in views(z,nets):
                tr=refs[r,q,d,w].copy()
                if (refs[:,:,:,w]!=tr).any() or len(set(tr))!=len(z['departures'][w]):tr[:]=-1
                ys,xs=np.array([center(m) for m in caps]).T
                anchor=np.where(ms[:,ys,xs],np.arange(k)[:,None],-1).max(0,initial=-1)
                records.append((r,q,s,d,w,k,pair,x,y,anchor,(ms[:,None]&caps).sum((2,3)),caps.sum((1,2)),tr,features,app))
        dest=root/f'{ident}.pkl.gz';tmp=dest.with_suffix('.partial')
        with gzip.open(tmp,'wb',compresslevel=1) as f:pickle.dump(records,f,protocol=5)
        tmp.replace(dest);print(c,rank,ident,flush=True)


@torch.inference_mode()
def score(root):
    home=root.parent
    cuts=json.loads((home/'cap-surface-flow/thresholds.json').read_text())
    nets=[[load(GapReader(a=='variation'),home/'gap-variation-fit/results'/f'{s}-{a}-8000.pt') for a in ('mean','variation')] for s in (0,1)]
    old=[load(BindingModel('raw'),home/'motion-evidence-496/results'/f'{s}-evidence-8000.pt') for s in (0,1)]
    files=sorted(root.glob('500*.pkl.gz'));assert len(files)==64
    metrics={};layout={};rows=[]
    for file in files:
        ident=int(file.name.split('.')[0])
        with gzip.open(file,'rb') as f:rr=pickle.load(f)
        for s in (0,1):
            selected=[row for row in rr if row[2]==s]
            xx=np.concatenate([row[7] for row in selected]);ff=torch.from_numpy(np.concatenate([row[13] for row in selected]))
            previous=batch_scores(old[s],xx)
            new=np.array([net(ff).sigmoid().numpy() for net in nets[s]])
            offset=0
            for r,q,_,d,w,k,pair,x,y,anchor,ov,area,tr,features,app in selected:
                ix=slice(offset,offset+len(x));offset+=len(x)
                range_px,valid=spread(x)
                joins=[app<.5,(app<.5)&~(valid&(range_px>cuts[f'{s}_0']['threshold'])),(app<.5)&(previous[ix]<.5),
                       *[(app<.5)&(prob[ix]<.5) for prob in new],y==0]
                for m,join in enumerate(joins):
                    count=components(k,pair[join])[0];known=(tr>=0).all()
                    match=known and label_graph(k,pair,join,anchor,ov,area,tr)
                    rows.append([ident,s,r,q,d,w,m,count,len(set(tr)) if known else -1,match,int((features[:,-1]<1).any())])
            assert offset==len(xx)
    rows=np.array(rows);np.savez_compressed(root/'rows.npz',rows=rows)
    ids=np.unique(rows[:,0]);boot=np.random.default_rng(500).integers(64,size=(10000,64))
    for s,r,q,m in np.ndindex(2,3,2,6):
        b=rows[(rows[:,1]==s)&(rows[:,2]==r)&(rows[:,3]==q)&(rows[:,6]==m)]
        obs=[]
        for ident in ids:
            v=b[b[:,0]==ident];right=(v[:,7]==v[:,8])&(v[:,9]==1);assert len(v) in (8,16)
            obs.append([right.all(),right[v[:,4]==0].all(),right[v[:,4]==1].all(),right.mean(),(v[:,8]>=0).all()])
        key=f'{s}_{r}_{q}_{m}';mat=np.array(obs)
        metrics[key]={k:bounds(a,boot) for k,a in zip(('joint','forward','reverse','world_joint','verified'),mat.T)}
        uncertain=b[:,10]==1;correct=(b[:,7]==b[:,8])&(b[:,9]==1)
        metrics[key].update(incomplete_worlds=int(uncertain.sum()),incomplete_right=int((uncertain&correct).sum()))
        layout[key]=mat[:,0]
    effects={};gates={}
    for s in (0,1):
        relative=[];absolute=[]
        for r,q in np.ndindex(3,2):
            v=layout[f'{s}_{r}_{q}_4']
            for m in (0,1,2,3):
                delta=bounds(v-layout[f'{s}_{r}_{q}_{m}'],boot);effects[f'{s}_{r}_{q}_4-{m}']=delta
                if m==3:relative.append(delta[0]>=.05 and delta[1]>0 if (r,q)==(1,1) else delta[0]>=-.05)
            absolute.append(v.mean()>=.75)
        gates[s]=dict(image_variation=all(relative),adequate=all(absolute))
    (root/'final.json').write_text(json.dumps(dict(systems=metrics,effects=effects,gates=gates),indent=2)+'\n')
    np.savez_compressed(root/'layouts.npz',ids=ids,**layout)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--fold',type=int,choices=(0,1))
    a=p.parse_args()
    if a.cell is None:score(a.root)
    else:collect(a.root,a.cell,a.fold)
