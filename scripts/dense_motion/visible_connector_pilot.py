"""Audit physical pair labels and appearance errors on prominent connectors with image-derived cap markers."""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from dense_motion.repaint_center_data import settings,coatings
from dense_motion.four_cap_transfer import build_chain,window,pairs_from_masks,Reject
from dense_motion.temporal_connection_data import networks
from dense_motion.center_proposal_transfer import seeded_masks
from dense_motion.repaint_center_fit import model
from dense_motion.departure_forecast_data import queries
from dense_motion.appearance_lesson_score import scores as appearance
from dense_motion.pixel_path_control import spans
from dense_motion.assembly_score import components


def measured(z,w,record,app,caps):
    n,pairs,_,patches,y,_,ms=record
    overlap=(ms[:,None]&caps).sum((2,3))
    assigned=(2*overlap>=ms.sum((1,2))[:,None])&(2*overlap>=caps.sum((1,2)))
    owner=np.where(assigned.sum(1)==1,assigned.argmax(1),-1) if n else np.array([],int)
    try:
        coords,truth,_=queries(z,w);verified=True
    except Reject:
        return {},len(pairs),False,False,False
    anchor=np.max(np.where(ms[:,coords[:,0],coords[:,1]],np.arange(n)[:,None],-1),axis=0,initial=-1)
    def exact(v):
        group=components(n,[p for p,j in zip(pairs,v,strict=True) if j])[1]
        found=anchor>=0;chosen=np.zeros((len(caps),n),bool)
        chosen[found]=group[None,:]==group[anchor[found],None]
        hit=chosen@overlap>=.5*caps.sum((1,2))
        return bool(found.all() and np.array_equal(hit,truth[:,None]==truth))
    if pairs:
        rgb=np.asarray(patches);pred=appearance(app,rgb,'full')>=.5
        simple=np.array([not spans(im) for im in (abs(rgb[:,:3].astype(np.int16)-rgb[:,3:]).max(1)>10)])
    else:pred=simple=[]
    by={}
    for i,(a,b) in enumerate(pairs):
        u,v=sorted((int(owner[a]),int(owner[b])))
        if u<0 or u==v:continue
        key=u,v
        by[key]=None if key in by else (y[i],float(truth[u]!=truth[v]),pred[i],simple[i])
    return {k:v for k,v in by.items() if v is not None},len(pairs),verified,exact(y==0),exact(np.asarray(pred,bool)==0)


@torch.inference_mode()
def collect(root,c):
    home=root.parent;cal=json.loads((home/'center-readout-481/thresholds.json').read_text())
    nets=[]
    for s in (0,1):
        det,_,apps=networks(home/'mixed-paint-lesson',s,False);mark=model().eval()
        mark.load_state_dict(torch.load(home/'repaint-centers/results'/f'{s}-varied-2000.pt',weights_only=True,map_location='cpu'))
        nets.append((det,apps['start'],mark,cal[str(s)]['centroid']['threshold']))
    paired=[];world=[];bad=Counter();ids=[]
    for rank in range(8):
        n=3+(rank//4+c)%2;paint=settings(c+101,rank,n,False)
        for attempt in range(1000):
            ident=483000000+c*200000+rank*1000+attempt
            try:
                films=[build_chain(ident,c,rank,(.85,1.15)[(rank//2+c)%2],False,n,graph=('bend','branch')[(rank+c)%2] if n==4 else None,
                                   nudge=False,cap_evidence=True,track_evidence=True,end_departures=True,paint_override=paint,link_paint=coat)
                       for coat in coatings(ident,c+0,rank,False)]
                break
            except Reject as exc:bad[str(exc)]+=1
        else:raise RuntimeError((c,rank,bad))
        ids.append(ident);mapped={}
        for q,z in enumerate(films):
            frames=z['movies'].reshape(-1,128,128,3);tensor=torch.from_numpy(frames);keep=window(z)
            rev=dict(z,movies=z['movies'][:,::-1].copy(),departures=z['end_departures'],cap_masks=z['track_masks'][:,-1])
            for s,(det,app,mark,cut) in enumerate(nets):
                logits=det(tensor).numpy();probs=mark(tensor)[:,0].sigmoid().numpy()
                ms=[seeded_masks(pic,z['empty'],keep,l,p,'centroid',cut) for pic,l,p in zip(frames,logits,probs,strict=True)]
                ix=np.arange(len(ms)).reshape(-1,5)[:,::-1].ravel()
                for d,(obs,masks) in enumerate(((z,ms),(rev,[ms[i] for i in ix]))):
                    observations=pairs_from_masks(obs,masks,return_masks=True)
                    for w,record in enumerate(observations):
                        valid,k,ok,oracle,learned=measured(obs,w,record,app,obs['cap_masks'][w])
                        world.append([ident,s,q,d,w,n,k,ok,oracle,learned])
                        mapped[s,q,d,w]=valid
        for s in (0,1):
            for d in (0,1):
                for w in range(2**(n-1)):
                    left,right=mapped[s,0,d,w],mapped[s,1,d,w]
                    for cap in sorted(left.keys()&right.keys()):
                        a,b=left[cap],right[cap]
                        assert a[1]==b[1]
                        if not (np.isfinite(a[0]) and np.isfinite(b[0])):continue
                        paired.append([ident,s,d,w,*cap,a[1],a[0],b[0],a[2],b[2],a[3],b[3]])
        print(c,rank,ident,n,flush=True)
    np.savez_compressed(root/f'{c}.npz',ids=ids,world=world,pairs=paired)
    (root/f'audit-{c}.json').write_text(json.dumps(dict(ids=ids,geometry_rejections=bad)))


def score(root):
    files=[np.load(root/f'{c}.npz') for c in range(4)]
    ids=np.concatenate([z['ids'] for z in files]);assert len(set(ids))==len(ids)==32
    w=np.concatenate([z['world'] for z in files]);p=np.concatenate([z['pairs'] for z in files]);stats={}
    physical=sum(bool(w[w[:,0]==i,7].all()) for i in ids)
    for s in (0,1):
        a=p[p[:,1]==s];v=w[w[:,1]==s]
        cells=[v[(v[:,0]==i)&(v[:,2]==q)&(v[:,3]==d)] for i in ids for q in (0,1) for d in (0,1)]
        usable=sum(bool((cell[:,6]>0).any()) for cell in cells)
        agreement=(a[:,6]==a[:,7])&(a[:,6]==a[:,8])
        correct=[(a[:,k]==a[:,6]).mean() for k in (9,10,11,12)]
        scores={}
        for q in (0,1):
            for d in (0,1):
                sub=[v[(v[:,0]==i)&(v[:,2]==q)&(v[:,3]==d)] for i in ids]
                scores[f'{q}_{d}']=[sum(bool((j[:,7].astype(bool)&j[:,k].astype(bool)).all()) for j in sub) for k in (8,9)]
        cl=[int((a[:,6]==k).sum()) for k in (0,1)]
        stats[s]=dict(used_cells=usable,total_cells=len(cells),joined=cl[0],separate=cl[1],both_agree=int(agreement.sum()),matched=len(a),
                     paired_classification=correct,layout_oracle_and_appearance=scores,
                     qualified=bool(usable>=.9*len(cells) and min(cl)>=100 and agreement.mean()>=.95 and physical>=.95*len(ids)))
    (root/'final.json').write_text(json.dumps(dict(layouts=len(ids),verified_layouts=physical,seeds=stats),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);a=p.parse_args()
    if a.cell is None:score(a.root)
    else:collect(a.root,a.cell)
