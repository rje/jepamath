"""Trace which marked caps are distinguishable by native proposals at either end of one movie."""
from pathlib import Path
from itertools import product
import json
import argparse
import numpy as np
import torch
from dense_motion.temporal_connection_held import build_chain,queries,networks,freeze_scene,Reject
from dense_motion.conditional_image_data import BLUE
from dense_motion.two_groups import scene
from dense_motion.temporal_connection_fit import tensors,reader,arm_input
from dense_motion.departure_forecast_score import one_world
from dense_motion.covered_assemblies import components
from dense_motion.covered_memory_score import draws,describe


@torch.inference_mode()
def run(root,c):
    home=root.parent;ref=home/'connector-contrast';folder=root/f'cell-{c}';folder.mkdir(exist_ok=True,parents=True)
    ids=json.loads((ref/'bank'/f'audit-{c}.json').read_text())['ids'];nets=[]
    for s in (0,1):
        det,mot,apps=networks(home/'mixed-paint-lesson',s,False)
        head=reader().eval();head.load_state_dict(torch.load(home/'temporal-connection/results'/f'{s}-temporal-8000.pt',weights_only=True,map_location='cpu'))
        nets.append((det,mot,apps['start'],head))
    out={}
    for rank,ident in enumerate(ids):
        gray=.98 if np.dot(scene(ident,c).scene.box.color[:3],[.2126,.7152,.0722])<.5 else .02
        for t,q in product((0,1),repeat=2):
            z=build_chain(ident,c,rank,(.85,1.15)[rank%2],bool(t),4,graph='branch',nudge_scale=(.48,1.)[(rank//2+c)%2],paint_override=BLUE,cap_evidence=True,track_evidence=True,end_departures=True,link_paint=None if q==0 else (gray,gray,gray,1.))
            rev=dict(z,movies=z['movies'][:,::-1].copy(),cap_masks=z['track_masks'][:,-1],departures=z['end_departures'])
            for d,obs in enumerate((z,rev)):
                truth=[];verified=[]
                for w in range(8):
                    try:
                        record=queries(obs,w)
                        if d:np.testing.assert_array_equal(record[1],owners[w])
                        verified.append(True)
                    except Reject:
                        if not d:raise
                        caps=obs['cap_masks'][w];coords=[]
                        for mask in caps:
                            pts=np.argwhere(mask);coords.append(pts[np.argmin(np.square(pts-pts.mean(0)).sum(1))])
                        gone=abs(obs['movies'][w,0].astype(np.int16)-obs['departures'][w]).max(-1)>10
                        record=(np.array(coords),owners[w],gone[owners[w]]&caps.any(0))
                        verified.append(False)
                    truth.append(record)
                if not d:owners=np.stack([a[1] for a in truth])
                for s,(det,mot,app,head) in enumerate(nets):
                    record=[]
                    for w,(n,pairs,m,y,known,ms,valid,feat) in enumerate(freeze_scene(obs,det,mot,app)):
                        coord,owner,events=truth[w];caps=obs['cap_masks'][w];area=ms.sum((1,2))
                        anc=ms[:,coord[:,0],coord[:,1]]
                        anchors=np.max(np.where(anc,np.arange(n)[:,None],-1),axis=0,initial=-1);found=anchors>=0
                        collision=np.triu((anchors[:,None]==anchors[None])&(owner[:,None]!=owner[None])&found[:,None]&found[None],1).any()
                        outrow=[n,int((~found).sum()),int(collision),int(known)]
                        if pairs:
                            X,base=tensors(dict(features=feat,motion=m,available=valid))
                            yes=(base+head(arm_input(X,'temporal')).flatten()).numpy()<0
                        else:yes=[]
                        gone=abs(obs['movies'][w,0].astype(np.int16)-obs['departures'][w]).max(-1)>10
                        hit=(ms[:,None]&gone).sum((2,3))>=.5*area[:,None];clear=hit.sum(1)==1
                        assert clear.sum()==known
                        anygroup=np.where(clear,hit.argmax(1),np.arange(n)+len(gone))
                        for grp in [components(n,[p for p,ok in zip(pairs,yes,strict=True) if ok])[1],components(n,[p for p,ok in zip(pairs,y==0,strict=True) if ok])[1],anygroup]:
                            exact,_,_=one_world(grp,anchors,owner,area,(ms[:,None]&caps).sum((2,3)),(ms[:,None]&events).sum((2,3)),caps.sum((1,2)),events.sum((1,2)))
                            outrow.extend([int(exact.all()),exact.mean()])
                        record.append([*outrow,verified[w]])
                    out.setdefault(f'{s}_{t}_{q}_{d}',[]).append(record)
        print(c,rank,ident,flush=True)
    np.savez_compressed(folder/'data.npz',ids=ids,**out)


def summary(root):
    records=[np.load(root/f'cell-{c}/data.npz') for c in range(4)];rd=draws(4,16,466625)
    stats={};effects={};archive={};ref=np.load(root.parent/'connector-contrast/layouts.npz')
    np.testing.assert_array_equal(np.concatenate([f['ids'] for f in records]),ref['ids'])
    for s,t,q,d in product((0,1),repeat=4):
        k=f'{s}_{t}_{q}_{d}';chunks=[]
        for f in records:
            a=f[k]
            # Earlier completed cells required every endpoint to pass the strict
            # film check, and therefore did not need an explicit validity column.
            if a.shape[-1]==10:a=np.concatenate((a,np.ones_like(a[:,:,:1])),axis=-1)
            chunks.append(a)
        v=np.concatenate(chunks)
        groups={'regions':v[:,:,0].mean(1),'all_anchors':(v[:,:,1]==0).all(1),'no_collision':(v[:,:,2]==0).all(1),
                'usable_anchors':((v[:,:,1]==0)&(v[:,:,2]==0)).all(1),'separate_regions':v[:,7,0],
                'separate_anchors':v[:,7,1]==0,'separate_collision':v[:,7,2]}
        verified=v[:,:,10].astype(bool);groups['all_verified']=verified.all(1)
        for method,i in [('native',4),('removal',6),('unrestricted',8)]:
            exact=v[:,:,i].astype(bool)
            groups[method]=(exact&verified).all(1)
            groups[method+'_upper']=(exact|~verified).all(1)
            groups[method+'_direct']=(v[:,:,i+1]*verified).mean(1)
            groups[method+'_separate']=exact[:,7]&verified[:,7]
        if d==0:
            for a,method in [('temporal-8000','native'),('removal','removal')]:
                np.testing.assert_array_equal(groups[method],ref[f'{s}_{t}_{3*q}_{a}'])
        for m,obs in groups.items():
            key=k+'_'+m;archive[key]=obs;stats[key]=describe(obs,rd)
            if d:effects[key]=describe(obs.astype(float)-archive[f'{s}_{t}_{q}_0_{m}'],rd)
    (root/'final.json').write_text(json.dumps(dict(systems=stats,effects=effects),indent=2)+'\n')
    np.savez_compressed(root/'layouts.npz',**archive)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);a=p.parse_args()
    if a.cell is None:summary(a.root)
    else:run(a.root,a.cell)
