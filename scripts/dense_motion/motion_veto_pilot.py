"""Measure the independent motion that a pair of individually marked caps actually shows."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from dense_motion.cap_support_probe import locations,changed_masks
from dense_motion.visible_connector_pilot import model,build_chain,pairs_from_masks,Reject,window
from dense_motion.repaint_center_data import settings,coatings
from dense_motion.marked_lift import PIGMENTS,diff


def film(ident,c,rank,n,paint,coat,nudge,edit=False):
    return build_chain(ident,c,rank,(.85,1.15)[(rank//2+c)%2],True,n,graph=('bend','branch')[(rank+c)%2] if n==4 else None,nudge=nudge,
        nudge_scale=(.48,1.)[(rank//3+c)%2],cap_evidence=True,track_evidence=True,end_departures=True,paint_override=paint,link_paint=coat,require_cap_visibility=not edit)


def mark_reference(z,ident,c,rank,paint,coat,nudge):
    n=len(paint);nw=len(z['movies']);owners=np.full((2,nw,n),-1);coords=np.full((nw,5,n,2),np.nan)
    for i in range(n):
        edits=[]
        for pigment in PIGMENTS:
            alt=paint.copy();alt[i]=pigment;edits.append(film(ident,c,rank,n,alt,coat,nudge,True))
        marks=diff(edits[0]['movies'],z['movies'])|diff(edits[1]['movies'],z['movies'])
        for w in range(nw):
            for t in range(5):
                pix=np.argwhere(marks[w,t])
                if len(pix)>=12:coords[w,t,i]=pix.mean(0)
            for d,key in enumerate(('departures','end_departures')):
                after=diff(edits[0][key][w],z[key][w])|diff(edits[1][key][w],z[key][w])
                before=marks[w,4*d];area=before.sum();ret=(before&after).sum((1,2))/max(area,1)
                gone=ret<=.10
                if area>=12 and gone.sum()==1 and np.all(gone|(ret>=.90)):owners[d,w,i]=gone.argmax()
    return owners,coords


@torch.inference_mode()
def collect(root,c,panel=495):
    cut=json.loads((root.parent/'center-readout-481/thresholds.json').read_text())
    nets=[]
    for s in (0,1):
        m=model().eval();m.load_state_dict(torch.load(root.parent/'repaint-centers/results'/f'{s}-varied-2000.pt',weights_only=True,map_location='cpu'))
        nets.append((m,cut[str(s)]['centroid']['threshold']))
    rows=[];layouts=[];reject=Counter();tracks=[[],[]]
    for rank in range(24 if panel==496 else 8):
        n=3+(rank//4+c)%2;paint=settings(c+101,rank,n,False)
        for at in range(1000):
            ident=panel*1000000+c*200000+rank*1000+at;coat=coatings(ident,c,rank,False)[(rank+c)%2]
            try:
                twins=[film(ident,c,rank,n,paint,coat,bool(j)) for j in (0,1)];break
            except Reject as exc:reject[str(exc)]+=1
        else:raise RuntimeError((c,rank,reject))
        np.testing.assert_array_equal(twins[0]['movies'][:,0],twins[1]['movies'][:,0])
        refs=[mark_reference(z,ident,c,rank,paint,coat,bool(j)) for j,z in enumerate(twins)]
        own=np.array([r[0] for r in refs]);pts=np.array([r[1] for r in refs])
        good=(own==own[0,0]).all((0,1))&(own>=0).all((0,1))&np.isfinite(pts).all((0,2,4))
        known=[good[w].all() and len(set(own[0,0,w]))==len(twins[0]['departures'][w]) for w in range(2**(n-1))]
        layouts.append([ident,n,all(known)]);lookup={}
        for j,z in enumerate(twins):
            frames=z['movies'].reshape(-1,128,128,3);keep=window(z)
            rev=dict(z,movies=z['movies'][:,::-1].copy(),cap_masks=z['track_masks'][:,-1],departures=z['end_departures'])
            for s,(net,threshold) in enumerate(nets):
                heat=net(torch.from_numpy(frames))[:,0].sigmoid().numpy()
                masks=[changed_masks(f,z['empty'],keep,locations(h,keep,'centroid',threshold)) for f,h in zip(frames,heat)]
                order=np.arange(len(masks)).reshape(-1,5)[:,::-1].ravel()
                for d,(view,seq) in enumerate(((z,masks),(rev,[masks[i] for i in order]))):
                    for w,(_,pairs,x,_,y,_,ms) in enumerate(pairs_from_masks(view,seq,return_masks=True)):
                        caps=view['cap_masks'][w];overlap=(ms[:,None]&caps).sum((2,3))
                        match=(2*overlap>=ms.sum((1,2))[:,None])&(2*overlap>=caps.sum((1,2)))
                        owner=np.where(match.sum(1)==1,match.argmax(1),-1)
                        selected={}
                        for i,(a,b) in enumerate(pairs):
                            u,v=sorted(owner[[a,b]])
                            if u<0 or u==v or not good[w,[u,v]].all():continue
                            key=(int(u),int(v));selected[key]=None if key in selected else (y[i],x[i])
                        lookup[j,s,d,w]={k:v for k,v in selected.items() if v is not None and np.isfinite(v[0])}
        for s in (0,1):
            for w in range(2**(n-1)):
                cells=[lookup[j,s,d,w] for j,d in np.ndindex(2,2)]
                for u,v in sorted(set.intersection(*(set(a) for a in cells))):
                    k=(u,v);dist=np.linalg.norm(pts[:,w,:,u]-pts[:,w,:,v],axis=-1)
                    effect=np.abs(dist[1]-dist[0]).max()
                    target=int(own[0,0,w,u]!=own[0,0,w,v])
                    rows.append([ident,s,w,u,v,target,effect,*[a[k][0] for a in cells]])
                    if panel==496:tracks[s].append(np.asarray([a[k][1] for a in cells],np.float32).reshape(2,2,9,4,3))
        print(c,rank,ident,all(known),flush=True)
    np.savez_compressed(root/f'{c}.npz',rows=rows,layouts=layouts)
    if panel==496:
        for s,data in enumerate(tracks):np.savez_compressed(root/f'tracks-{c}-{s}.npz',x=data)
    (root/f'geometry-{c}.json').write_text(json.dumps(reject))


def score(root,panel=495):
    zs=[np.load(root/f'{c}.npz') for c in range(4)];a=np.concatenate([z['rows'] for z in zs]);lay=np.concatenate([z['layouts'] for z in zs])
    nlayouts=96 if panel==496 else 32
    assert len(set(lay[:,0]))==nlayouts;stats={}
    for s in (0,1):
        b=a[a[:,1]==s];same=b[:,5]==0;seen=b[:,6]>=.75;agree=(b[:,7:]==b[:,5,None]).all(1)
        npos=int((~same&seen).sum());nneg=int((~same).sum());njoin=int(same.sum());false=float(seen[same].mean());sensitivity=float(seen[~same].mean())
        stats[s]=dict(complete_layouts=int(lay[:,2].sum()),matched=len(b),both_directions_and_movies_agree=int(agree.sum()),same_group=njoin,
                      silent_separate=nneg,visibly_separate=npos,separate_visible_rate=sensitivity,same_group_over_threshold=false,
                      rejected=bool(lay[:,2].sum()<.95*nlayouts or agree.mean()<.95 or min(npos,nneg,njoin)<100 or sensitivity<.5 or false>.10))
    (root/'final.json').write_text(json.dumps(stats,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--panel',type=int,choices=(495,496),default=495);a=p.parse_args()
    if a.cell is None:score(a.root,a.panel)
    else:collect(a.root,a.cell,a.panel)
