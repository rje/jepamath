"""Rebuild five-view ordinary patch features on witnessed motion and tabbed replay layouts."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from dense_motion.motion_evidence_held import (load,model,settings,coatings,appearance,window,locations,changed_masks,
    pairs_from_masks,raw_track)
from dense_motion.motion_veto_pilot import film
from dense_motion.marked_lift import render
from dense_motion.appearance_lesson_fit import inputs


def networks(home):
    cuts=json.loads((home/'center-readout-481/thresholds.json').read_text())
    return [(load(model(),home/'repaint-centers/results'/f'{s}-varied-2000.pt'),cuts[str(s)]['centroid']['threshold'],
             load(appearance(),home/'direct-connection-489/results'/f'{s}-colift-8000.pt')) for s in (0,1)]


def patch_features(net,raw,av,x):
    if not len(x):return np.empty((0,100),np.float32),np.empty(0)
    input_patches=inputs(torch.from_numpy(raw[av]),'full')
    hidden=np.zeros((len(input_patches),48),np.float32);prob=np.zeros(len(hidden))
    offset=0
    for images in input_patches.split(256):
        for flip in ((),(-1,),(-2,),(-1,-2)):
            encoded=net[:-1](images.flip(flip) if flip else images)
            hidden[offset:offset+len(images)]+=encoded.numpy()*.25
            prob[offset:offset+len(images)]+=net[-1](encoded).flatten().sigmoid().numpy()*.25
        offset+=len(images)
    feats=np.zeros((*av.shape,48),np.float32);feats[av]=hidden
    av3=av[:,:,None]
    mean=feats.sum(1)/av3.sum(1)
    width=np.where(av3,feats,-np.inf).max(1)-np.where(av3,feats,np.inf).min(1)
    dist=32*np.linalg.norm(x[:,:5,0,:2]-x[:,:5,1,:2],axis=-1)
    mean_dist=(dist*av).sum(1)/av.sum(1)
    extent=np.where(av,dist,-np.inf).max(1)-np.where(av,dist,np.inf).min(1)
    std=np.sqrt(((dist-mean_dist[:,None])**2*av).sum(1)/av.sum(1))
    scores=np.zeros(av.shape);scores[av]=np.clip(prob,1/(1+np.exp(12)),1/(1+np.exp(-12)))
    summary=np.column_stack((mean,width,mean_dist,extent,std,av.mean(1))).astype(np.float32)
    assert np.isfinite(summary).all()
    return summary,scores.sum(1)/av.sum(1)


def views(z,nets):
    flat=z['movies'].reshape(-1,128,128,3);keep=window(z)
    rev=dict(z,movies=z['movies'][:,::-1].copy(),departures=z['end_departures'],cap_masks=z['track_masks'][:,-1])
    for s,(mark,cut,read) in enumerate(nets):
        heat=mark(torch.from_numpy(flat))[:,0].sigmoid().numpy()
        masks=[changed_masks(f,z['empty'],keep,locations(h,keep,'centroid',cut)) for f,h in zip(flat,heat)]
        order=np.arange(len(masks)).reshape(-1,5)[:,::-1].ravel()
        for d,(view,seq) in enumerate(((z,masks),(rev,[masks[i] for i in order]))):
            for w,(n,pairs,x,initial,y,_,ms) in enumerate(pairs_from_masks(view,seq,return_masks=True)):
                raw,av=raw_track(view,w,pairs,x,initial,ms);x=np.asarray(x,np.float32).reshape(-1,9,4,3)
                features,p=patch_features(read,raw,av,x)
                yield s,d,w,n,np.asarray(pairs,int).reshape(-1,2),x,y,ms,view['cap_masks'][w],features,p


@torch.inference_mode()
def collect(root,c,panel):
    home=root.parent;nets=networks(home)
    if panel==489:
        ids=np.load(home/'direct-connection-489'/f'{c}.npz')['ids'];by=[[],[]];layouts=[[],[]]
        for rank,ident in enumerate(ids):
            n=3+(rank//4+c)%2;paint=settings(c+101,rank,n,False)
            for coat in coatings(ident,c,rank,False):
                z=render(ident,c,rank,n,paint,coat)
                for s,d,w,k,pair,x,y,ms,caps,features,p in views(z,nets):
                    if len(features):
                        by[s].append(features);layouts[s].extend([ident]*len(features))
            print(c,rank,flush=True)
        for s in (0,1):np.savez_compressed(root/f'489-{c}-{s}.npz',features=np.concatenate(by[s]),ids=layouts[s])
        return
    source=home/'motion-evidence-496'
    data=np.load(source/f'{c}.npz')
    tables=[];native=[];bank=[];maps=[]
    for s in (0,1):
        table=data['rows'][data['rows'][:,1]==s]
        ok=np.isin(table[:,0],data['layouts'][data['layouts'][:,2]==1,0])&(table[:,7:]==table[:,5,None]).all(1)&((table[:,5]==0)|(table[:,6]>=.75))
        tab=table[ok];tables.append(tab)
        native.append(np.load(source/f'tracks-{c}-{s}.npz')['x'][ok])
        bank.append(np.full((len(tab),2,2,100),np.nan,np.float32))
        maps.append({tuple(map(int,v[[0,2,3,4]])):i for i,v in enumerate(tab)})
    for rank,(ident,n,_) in enumerate(data['layouts']):
        paint=settings(c+101,rank,n,False);coat=coatings(ident,c,rank,False)[(rank+c)%2]
        for j in (0,1):
            z=film(ident,c,rank,n,paint,coat,bool(j))
            for s,d,w,k,pair,x,y,ms,caps,features,p in views(z,nets):
                ov=(ms[:,None]&caps).sum((2,3));matched=(2*ov>=ms.sum((1,2))[:,None])&(2*ov>=caps.sum((1,2)))
                owner=np.where(matched.sum(1)==1,matched.argmax(1),-1)
                for h,(a,b) in enumerate(pair):
                    u,v=sorted(owner[[a,b]]);i=maps[s].get((ident,w,u,v))
                    if i is None:continue
                    np.testing.assert_array_equal(native[s][i,j,d],x[h])
                    assert tables[s][i,5]==y[h] and not np.isfinite(bank[s][i,j,d]).any()
                    bank[s][i,j,d]=features[h]
        print(c,rank,flush=True)
    for s in (0,1):
        assert np.isfinite(bank[s]).all()
        np.savez_compressed(root/f'496-{c}-{s}.npz',features=bank[s],ids=tables[s][:,0].astype(int),y=tables[s][:,5].astype(int))


def prepare(root):
    dest=root/'upload';dest.mkdir(exist_ok=True);quality={}
    for s in (0,1):
        fresh=[np.load(root/f'496-{c}-{s}.npz') for c in range(4)]
        replay=[np.load(root/f'489-{c}-{s}.npz') for c in range(4)]
        features,ids,labels=(np.concatenate([a[k] for a in fresh]) for k in ('features','ids','y'))
        rx,ri=(np.concatenate([a[k] for a in replay]) for k in ('features','ids'))
        old=np.load(root.parent/'motion-evidence-496/upload'/f'{s}.npz')
        for k,a in [('ids',ids),('y',labels)]:np.testing.assert_array_equal(old[k],a)
        assert np.isfinite(features).all() and np.isfinite(rx).all() and len(np.unique(ids))>=90 and len(np.unique(ri))==96 and min(np.bincount(labels))>=100
        quality[s]=dict(motion_layouts=len(np.unique(ids)),replay_layouts=len(np.unique(ri)),joined=int((labels==0).sum()),separate=int(labels.sum()),replay=len(rx))
        np.savez_compressed(dest/f'{s}.npz',x=features,ids=ids,y=labels,replay=rx)
    (root/'quality.json').write_text(json.dumps(quality,indent=2)+'\n')
    lock={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.glob('*.npz'))}
    Path(__file__).with_name('gap-variation-lock.json').write_text(json.dumps(lock,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--panel',type=int,choices=(489,496))
    a=p.parse_args()
    if a.cell is None:prepare(a.root)
    else:collect(a.root,a.cell,a.panel)
