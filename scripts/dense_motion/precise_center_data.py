"""Audit reversible pigment changes as subpixel teaching signals on native video proposals."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.distance import cdist
from dense_motion.two_weak_probes import settings,coatings,networks,Reject
from dense_motion.rotation_nudge_test import film as nudge
from dense_motion.marked_lift import render,PIGMENTS,diff
from dense_motion.motion_evidence_held import locations,changed_masks,window


def film(ident,c,rank,n,paint,coat,edit=False,all_departures=False):
    touching=(rank//2+rank//4+c)%2
    if all_departures:
        from dense_motion.motion_evidence_held import build_chain
        return build_chain(ident,c,rank,(.85,1.15)[(rank//2+c)%2],bool(touching),n,graph=('bend','branch')[(rank+c)%2] if n==4 else None,
                           nudge=bool(touching),nudge_scale=.48 if touching else 1.,cap_evidence=True,track_evidence=True,end_departures=True,
                           paint_override=paint,link_paint=coat,require_cap_visibility=not edit,all_departures=True)
    if touching:return nudge(ident,c,rank,n,paint,coat,edit,strength=0,turn=1)
    return render(ident,c,rank,n,paint,coat,edit)


def crops(im,empty,masks):
    rgb=np.concatenate((im,empty),axis=-1)
    rgb=np.pad(rgb,((9,9),(9,9),(0,0)),mode='edge')
    for m in masks:
        mu=np.argwhere(m).mean(0);y,x=np.rint(mu).astype(int)
        seg=np.pad(m,9)[y:y+19,x:x+19]
        crop=np.dstack((rgb[y:y+19,x:x+19],seg.astype(np.uint8)*255)).transpose(2,0,1)
        yield mu,np.array([y,x]),crop


def mark_assignment(pred,masks):
    if not len(pred) or not len(masks):return {}
    dist=np.stack([cdist(pred,np.argwhere(m)).min(1) for m in masks],axis=1)
    belongs=(dist==dist.min(1,keepdims=True))&(dist<=2.)
    belongs&=(belongs.sum(1)==1)[:,None]&(belongs.sum(0)==1)[None]
    i,j=np.where(belongs);return {b:pred[a] for a,b in zip(i,j)}


@torch.inference_mode()
def collect(root,c,panel,group_witness=False):
    nets=networks(root.parent);targets=[];detections=[];hashes=[];crop_images=[[],[]];labels=[[],[]];keys=[[],[]]
    mask_audits=[]
    for rank in range(8 if panel==504 else 24):
        n=3+(rank//4+c)%2;r=(rank//2+rank//4+c)%2;paint=settings(c+101,rank,n,False)
        for at in range(1000):
            ident=panel*1000000+c*200000+rank*1000+at;coats=coatings(ident,c,rank,False)
            try:films=[film(ident,c,rank,n,paint,col,all_departures=group_witness) for col in coats];break
            except Reject:continue
        else:raise RuntimeError((panel,c,rank))
        for q,(z,coat) in enumerate(zip(films,coats)):
            ix=[0,len(z['movies'])-1];frames=z['movies'][ix];caps=z['track_masks'][ix];keep=window(z)
            paint_xy=np.full((2,5,n,2),np.nan);foot_xy=paint_xy.copy()
            if group_witness:
                departed=np.zeros(frames.shape[:-1],bool)
                for j,w in enumerate(ix):
                    np.testing.assert_array_equal(z['pose_lifts'][w][0],z['departures'][w])
                    np.testing.assert_array_equal(z['pose_lifts'][w][4],z['end_departures'][w])
                    for t in range(5):departed[j,t]=diff(z['pose_lifts'][w][t],frames[j,t]).any(0)
                scene_change=diff(frames,z['empty'])
            for i in range(n):
                witness=np.zeros(frames.shape[:-1],bool)
                for pigment in PIGMENTS:
                    repaint=paint.copy();repaint[i]=pigment
                    alternate=film(ident,c,rank,n,repaint,coat,True)['movies'][ix]
                    witness|=diff(alternate,frames)
                for j,t in np.ndindex(2,5):
                    actual=caps[j,t,i];foot_xy[j,t,i]=np.argwhere(actual).mean(0)
                    raw=witness[j,t]
                    if group_witness:
                        candidates=(raw,raw&scene_change[j,t],raw&departed[j,t])
                        for arm,mask in enumerate(candidates):
                            points=np.argwhere(mask)
                            err=np.linalg.norm(points.mean(0)-foot_xy[j,t,i]) if len(points)>=12 else np.nan
                            mask_audits.append([ident,c,rank,n,r,q,ix[j],t,i,arm,len(points),err,(mask&~actual).sum(),(actual&~mask).sum(),(rank//2+c)%2])
                        raw=candidates[-1]
                    pts=np.argwhere(raw)
                    if len(pts)>=12:paint_xy[j,t,i]=pts.mean(0)
                    error=np.linalg.norm(paint_xy[j,t,i]-foot_xy[j,t,i])
                    targets.append([ident,c,rank,n,r,q,ix[j],t,i,len(pts),error,(rank//2+c)%2])
            for s,(net,cut,_) in enumerate(nets):
                heat=net(torch.from_numpy(frames.reshape(-1,128,128,3)))[:,0].sigmoid().numpy()
                for j,t in np.ndindex(2,5):
                    im=frames[j,t];marks=locations(heat[5*j+t],keep,'centroid',cut)
                    ms=changed_masks(im,z['empty'],keep,marks);cap=caps[j,t]
                    ov=(ms[:,None]&cap).sum((2,3));match=(2*ov>=cap.sum((1,2)))&(2*ov>=ms.sum((1,2))[:,None])
                    match&=(match.sum(0)==1)[None]&(match.sum(1)==1)[:,None];associated=mark_assignment(marks,ms)
                    for idx,(mu,origin,crop) in enumerate(crops(im,z['empty'],ms)):
                        hit=np.flatnonzero(match[idx])
                        if len(hit)!=1:continue
                        i=hit[0];target=paint_xy[j,t,i]-origin;physical=foot_xy[j,t,i]
                        key=[ident,c,rank,n,r,q,ix[j],t,i,s]
                        detections.append([*key,np.linalg.norm(mu-physical),np.linalg.norm(associated.get(idx,np.full(2,np.nan))-physical),
                                           np.max(abs(target)),*target])
                        hashes.append(hashlib.sha256(crop.tobytes(order='C')).hexdigest())
                        if panel==505 and np.isfinite(target).all() and np.max(abs(target))<=8:
                            crop_images[s].append(crop);labels[s].append(target);keys[s].append(key)
        print(c,rank,ident,flush=True)
    np.savez_compressed(root/f'{c}.npz',targets=targets,det=detections,hashes=hashes)
    if group_witness:np.savez_compressed(root/f'masks-{c}.npz',rows=mask_audits)
    if panel==505:
        for s in (0,1):np.savez_compressed(root/f'crops-{c}-{s}.npz',x=crop_images[s],y=np.asarray(labels[s],np.float32),key=keys[s])


def score(root,panel,group_witness=False):
    zz=[np.load(root/f'{c}.npz') for c in range(4)];targets=np.concatenate([z['targets'] for z in zz]);det=np.concatenate([z['det'] for z in zz])
    hx=np.concatenate([z['hashes'] for z in zz]);ids=np.unique(targets[:,0]);assert len(ids)==(32 if panel==504 else 96)
    complete=np.mean([np.isfinite(targets[targets[:,0]==i,10]).all() for i in ids]);err=targets[:,10];gates=[complete>=.95,(np.isfinite(err)&(err<=.75)).mean()>=.99]
    audit={}
    for col,name,maxval in [(1,'camera',4),(5,'coat',2),(3,'count',5),(11,'scale',2)]:
        for v in range(maxval):
            b=err[targets[:,col]==v]
            if not len(b):continue
            within=float((b<=.35).mean());good=b[np.isfinite(b)]
            audit[f'{name}_{v}']=dict(total=len(b),missing=int(len(b)-len(good)),mean=float(good.mean()),p95=float(np.quantile(good,.95)),within_035=within)
            if name in ('camera','coat'):gates.append(within>=.95)
    metrics={};duplicates={}
    for s in (0,1):
        bank={}
        for key,y in zip(hx[det[:,9]==s],det[det[:,9]==s,13:15]):
            if np.isfinite(y).all():bank.setdefault(str(key),[]).append(y)
        repeated=[np.array(v) for v in bank.values() if len(v)>1]
        duplicates[s]=dict(repeated=len(repeated),different_targets=sum(int(np.ptp(v,axis=0).max()>1.e-6) for v in repeated))
        for q in (0,1):
            b=det[(det[:,9]==s)&(det[:,5]==q)]
            coverage=len(b)/(targets[:,5]==q).sum();inside=float((b[:,12]<=8).mean());native=float(b[:,10].mean())
            hz=b[np.isfinite(b[:,11]),11]
            metrics[f'{s}_{q}']=dict(coverage=coverage,crop_interior=inside,native_error=native,heat_error=float(hz.mean()),heat_coverage=len(hz)/len(b))
            gates.append(coverage>=.90 and inside>=.99 and native>=.15)
    if group_witness:
        rows=np.concatenate([np.load(root/f'masks-{c}.npz')['rows'] for c in range(4)])
        masks={}
        for arm,name in enumerate(('paint','empty','lift')):
            a=rows[rows[:,9]==arm]
            if panel==504 and arm==0:
                orig=np.concatenate([np.load(root.parent/'precise-centers-504'/f'{c}.npz')['targets'] for c in range(4)])
                def sort(v):return v[np.lexsort(v[:,:9].T[::-1])]
                np.testing.assert_allclose(sort(a)[:,11],sort(orig)[:,10],atol=1e-9,equal_nan=True)
            masks[name]={}
            for col,desc in ((1,'camera'),(5,'coat'),(3,'count'),(14,'scale')):
                for v in np.unique(a[:,col]):
                    b=a[a[:,col]==v];err=b[:,11];ok=np.isfinite(err)
                    masks[name][f'{desc}_{int(v)}']=dict(n=len(b),missing=int((~ok).sum()),within_035=float((err<=.35).mean()),within_075=float((err<=.75).mean()),
                        mean=float(err[ok].mean()),p95=float(np.quantile(err[ok],.95)),extra=int(b[:,12].sum()),omitted=int(b[:,13].sum()))
        (root/'witness.json').write_text(json.dumps(masks,indent=2)+'\n')
    (root/'final.json').write_text(json.dumps(dict(layouts=len(ids),complete=float(complete),audits=audit,metrics=metrics,duplicates=duplicates,quality=bool(all(gates))),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--panel',type=int,choices=(504,505),required=True);p.add_argument('--cell',type=int);p.add_argument('--group-witness',action='store_true');a=p.parse_args()
    if a.cell is None:score(a.root,a.panel,a.group_witness)
    else:collect(a.root,a.cell,a.panel,a.group_witness)
