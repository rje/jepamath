"""Integrate the same frozen appearance estimate across available tracked native views."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.cap_support_probe import changed_masks, locations
from dense_motion.connector_coat_data import painted_owners, label_graph
from dense_motion.connector_coat_score import system, bounds
from dense_motion.marked_lift import render
from dense_motion.repaint_center_data import center
from dense_motion.temporal_connection_data import freeze_scene
from dense_motion.visible_connector_pilot import coatings, model, networks, Reject, settings, window


@torch.inference_mode()
def collect(root,c):
    panel=488
    cuts=json.loads((root.parent/'center-readout-481/thresholds.json').read_text())
    nets=[]
    for s in (0,1):
        det,mot,_=networks(root.parent/'mixed-paint-lesson',s,False)
        mark=model().eval()
        mark.load_state_dict(torch.load(root.parent/'repaint-centers/results'/f'{s}-varied-2000.pt',weights_only=True,map_location='cpu'))
        nets.append((det,mot,mark,cuts[str(s)]['centroid']['threshold'],{a:system(root,s,a) for a in ('tray','varied')}))
    output=[];counts=[]
    for rank in range(16):
        n=3+(rank//4+c)%2;paint=settings(c+101,rank,n,True)
        for attempt in range(1000):
            ident=panel*1000000+c*200000+rank*1000+attempt
            coats=coatings(ident,c,rank,True)
            try:
                films=[render(ident,c,rank,n,paint,coat) for coat in coats];break
            except Reject:
                pass
        else:raise ValueError((c,rank))
        own=np.array([painted_owners(z,ident,c,rank,paint,coat) for z,coat in zip(films,coats)])
        for q,z in enumerate(films):
            frames=z['movies'].reshape(-1,128,128,3);keep=window(z)
            rev=dict(z,movies=z['movies'][:,::-1].copy(),departures=z['end_departures'],cap_masks=z['track_masks'][:,-1])
            for s,(det,mot,mark,cut,readers) in enumerate(nets):
                heat=mark(torch.from_numpy(frames))[:,0].sigmoid().numpy()
                ms=[changed_masks(f,z['empty'],keep,locations(h,keep,'centroid',cut)) for f,h in zip(frames,heat)]
                ix=np.arange(len(ms)).reshape(-1,5)[:,::-1].ravel()
                for d,(view,seq) in enumerate(((z,ms),(rev,[ms[i] for i in ix]))):
                    for arm,net in readers.items():
                        for w,(k,pairs,_,y,_,mask,avail,features) in enumerate(freeze_scene(view,det,mot,net,proposal_masks=seq)):
                            if pairs:
                                prob=1/(1+np.exp(-4*features[:,:,0]))
                                first=prob[:,0]<.5;avg=((prob*avail).sum(1)/avail.sum(1))<.5
                                counts.append([ident,s,q,d,w,int(arm=='varied'),len(first),int(avail.sum()),int((first!=avg).sum())])
                            else:first=avg=np.empty(0,bool)
                            cap=view['cap_masks'][w];ys,xs=np.array([center(m) for m in cap]).T
                            anc=np.max(np.where(mask[:,ys,xs],np.arange(k)[:,None],-1),axis=0,initial=-1)
                            truth=own[q,d,w]
                            valid=(truth>=0).all() and (own[:,:,w]==truth).all() and len(set(truth))==len(view['departures'][w])
                            args=(anc,(mask[:,None]&cap).sum((2,3)),cap.sum((1,2)),truth)
                            hits=[bool(valid and label_graph(k,np.asarray(pairs,int).reshape(-1,2),j,*args)) for j in (first,avg,y==0)]
                            output.append([ident,s,q,d,w,int(arm=='varied'),valid,*hits])
        print(c,rank,ident,flush=True)
    np.savez_compressed(root/f'{c}.npz',rows=output,counts=counts)


def score(root):
    cells=[np.load(root/f'{c}.npz') for c in range(4)]
    a=np.concatenate([z['rows'] for z in cells]);cnt=np.concatenate([z['counts'] for z in cells])
    ids=np.unique(a[:,0]);assert len(ids)==64
    rd=np.random.default_rng(488299).integers(64,size=(10000,64))
    out={};effects={};gates={};bank={}
    for s,q,arm in np.ndindex(2,2,2):
        rows=a[(a[:,1]==s)&(a[:,2]==q)&(a[:,5]==arm)]
        for j,k in enumerate(('single','pooled','removal'),7):
            v=np.array([rows[rows[:,0]==i,j].all() for i in ids],float)
            key=f'{s}_{q}_{arm}_{k}';out[key]=bounds(v,rd);bank[key]=v
    for s in (0,1):
        for q in (0,1):
            v=bank[f'{s}_{q}_1_pooled']
            for nm,ref in [('view',f'{s}_{q}_1_single'),('practice',f'{s}_{q}_0_pooled')]:
                effects[f'{s}_{q}_{nm}']=bounds(v-bank[ref],rd)
        gates[s]={}
        for nm,margin in [('view',.05),('practice',.10)]:
            gain=effects[f'{s}_1_{nm}'];gates[s][nm]=bool(out[f'{s}_1_1_pooled'][0]>=.75 and gain[0]>=margin and gain[1]>0 and effects[f'{s}_0_{nm}'][0]>=-.05)
    coverage=[]
    for s in (0,1):
        v=cnt[(cnt[:,1]==s)&(cnt[:,2]==1)&(cnt[:,5]==1)]
        coverage.append(dict(seed=s, available_fraction=float(v[:,7].sum()/max(1,5*v[:,6].sum())),
                             changed_decisions=int(v[:,8].sum()),pairs=int(v[:,6].sum())))
    report=dict(layouts=64,verified=sum(bool(a[a[:,0]==i,6].all()) for i in ids),
                systems=out,effects=effects,gates=gates,coverage=coverage)
    (root/'final.json').write_text(json.dumps(report,indent=2)+chr(10))
    np.savez_compressed(root/'layouts.npz',ids=ids,**bank)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);a=p.parse_args()
    score(a.root) if a.cell is None else collect(a.root,a.cell)
