"""Measure physical group membership with known cap footprints or image-predicted foreground markers."""
import argparse
from pathlib import Path
from itertools import product
import json
import numpy as np
import torch
from scipy.ndimage import label
from scipy.spatial.distance import cdist
from dense_motion.center_readout_score import locations
from dense_motion.temporal_connection_data import networks,freeze_scene
from dense_motion.four_cap_transfer import window,partition,build_chain
from dense_motion.connector_contrast_data import BLUE,scene,queries
from dense_motion.temporal_connection_fit import reader,tensors
from dense_motion.repaint_center_fit import model
from dense_motion.assembly_score import components
from dense_motion.departure_forecast_score import one_world
from dense_motion.covered_memory_score import draws,describe


def seeded_masks(rgb,empty,keep,det_logits,center_logits,rule='peak',cut=.50):
    masks=partition(det_logits,keep)[0];delta=abs(rgb.astype(np.int16)-empty).max(-1)>10
    masks=masks[(masks&delta).sum((1,2))>=.5*masks.sum((1,2))]
    foreground=masks.any(0)
    regions,_=label(foreground,structure=np.ones((3,3),bool))
    yx=locations(center_logits,keep,rule,cut)
    pixels=np.argwhere(foreground)
    if not len(pixels) or not len(yx):return np.zeros((0,*keep.shape),bool)
    dist=cdist(yx,pixels);idx=dist.argmin(1)
    snapped=pixels[idx[dist[np.arange(len(yx)),idx]<=2]]
    centers=np.unique(snapped,axis=0)
    out=[]
    groups=regions[tuple(centers.T)]
    for j in np.unique(groups):
        pts=np.argwhere(regions==j);seeds=centers[groups==j]
        assignment=cdist(pts,seeds).argmin(1)
        for k in range(len(seeds)):
            mask=np.zeros_like(keep);mask[tuple(pts[assignment==k].T)]=True
            if (mask&delta).sum()>=.5*mask.sum():out.append(mask)
    return np.array(out,bool).reshape(-1,*keep.shape)


@torch.inference_mode()
def collect(root,c,arm):
    home=root.parent
    old=home/'connector-contrast';ids=json.loads((old/'bank'/f'audit-{c}.json').read_text())['ids']
    nets=[]
    for s in (0,1):
        det,mot,apps=networks(home/'mixed-paint-lesson',s,False)
        heads=[]
        for p in (home/'temporal-connection/results'/f'{s}-temporal-8000.pt',home/'direction-balanced-practice/results'/f'{s}-balanced-8000.pt'):
            net=reader().eval();net.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'));heads.append(net)
        mark=None;cut=.50
        trained_arm='varied' if arm=='centroid' else arm
        if arm=='centroid':
            cut=json.loads((home/'center-readout-481/thresholds.json').read_text())[str(s)]['centroid']['threshold']
        if arm!='physical':
            mark=model().eval();mark.load_state_dict(torch.load(home/'repaint-centers/results'/f'{s}-{trained_arm}-2000.pt',weights_only=True,map_location='cpu'))
        nets.append((det,mot,apps['start'],heads,mark,cut))
    out={}
    for rank,ident in enumerate(ids):
        gray=.98 if np.dot(scene(ident,c).scene.box.color[:3],[.2126,.7152,.0722])<.5 else .02
        for t,q in product((0,1),repeat=2):
            z=build_chain(ident,c,rank,(.85,1.15)[rank%2],bool(t),4,graph='branch',nudge_scale=(.48,1.)[(rank//2+c)%2],paint_override=BLUE,cap_evidence=True,track_evidence=True,link_paint=(gray,gray,gray,1.) if q else None)
            truth=[queries(z,w) for w in range(8)]
            for s,(det,mot,app,heads,mark,cut) in enumerate(nets):
                if arm=='physical':masks=z['track_masks'].reshape(-1,4,128,128)
                else:
                    frames=z['movies'].reshape(-1,128,128,3);obs=torch.from_numpy(frames);logits=det(obs).numpy();ctr=mark(obs)[:,0].sigmoid().numpy();keep=window(z)
                    masks=[seeded_masks(pic,z['empty'],keep,l,m,'centroid' if arm=='centroid' else 'peak',cut) for pic,l,m in zip(frames,logits,ctr,strict=True)]
                for w,(n,pairs,m,y,known,ms,valid,feat) in enumerate(freeze_scene(z,det,mot,app,proposal_masks=masks)):
                    coords,owner,events=truth[w];caps=z['cap_masks'][w]
                    anc=np.max(np.where(ms[:,coords[:,0],coords[:,1]],np.arange(n)[:,None],-1),axis=0,initial=-1)
                    area=ms.sum((1,2))
                    if pairs:
                        x,base=tensors(dict(motion=m,available=valid,features=feat))
                        votes=[(base+h(x).flatten()).numpy()<0 for h in heads]
                        votes.extend([m<.5,feat[:,0,0]<0,y==0])
                    else:votes=[[]]*5
                    for name,join in zip(('temporal','balanced','motion','appearance','removal'),votes,strict=True):
                        _,group=components(n,[p for p,ok in zip(pairs,join,strict=True) if ok])
                        exact,_,_=one_world(group,anc,owner,area,(ms[:,None]&caps).sum((2,3)),(ms[:,None]&events).sum((2,3)),caps.sum((1,2)),events.sum((1,2)))
                        key=f'{s}_{t}_{q}_{name}';out.setdefault(key,[]).append([*exact,(anc>=0).sum(),n])
        print(c,rank,ident,arm,flush=True)
    np.savez_compressed(root/f'{arm}-{c}.npz',ids=ids,**out)


def score(root,arm):
    files=[np.load(root/f'{arm}-{c}.npz') for c in range(4)];rd=draws(4,16,466771)
    old=np.load(root.parent/'connector-contrast/layouts.npz')
    np.testing.assert_array_equal(np.concatenate([v['ids'] for v in files]),old['ids'])
    stats={};effects={};archive={}
    for k in files[0]:
        if k=='ids':continue
        s,t,q,a=k.split('_');v=np.concatenate([f[k] for f in files]).reshape(64,8,6)
        joint=archive[k]=v[:,:,:4].all((1,2));stats[k]=dict(complete=describe(joint,rd),direct=describe(v[:,:,:4].mean((1,2)),rd),anchors=describe((v[:,:,4]==4).all(1),rd),regions=describe(v[:,:,5].mean(1),rd))
        if a in ('temporal','motion','removal'):
            ref=old[f'{s}_{t}_{3*int(q)}_{ {"temporal":"temporal-8000"}.get(a,a)}']
            effects[k]=describe(joint.astype(float)-ref,rd)
    (root/f'{arm}.json').write_text(json.dumps(dict(systems=stats,effects=effects),indent=2)+'\n')
    np.savez_compressed(root/f'{arm}-layouts.npz',**archive)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('arm',choices=('physical','tray','varied','centroid'));p.add_argument('--cell',type=int);a=p.parse_args()
    if a.cell is None:score(a.root,a.arm)
    else:collect(a.root,a.cell,a.arm)
