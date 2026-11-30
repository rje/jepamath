"""Trace changes in visible regions through frozen counting and physical removal forecasts."""
import argparse
from pathlib import Path
from itertools import product
import json

import numpy as np
import torch

from dense_motion.close_pair_paint_fit import DenseMotion,ARMS
from dense_motion.conditional_image_model import readers
from dense_motion.departure_forecast_score import one_world
from dense_motion.four_cap_transfer import observed_pairs,patches,patch_scores,batch_scores,components,load
from dense_motion.near_pair_score import matched,partition,describe,draws


def evaluate_scene(z,matched_view,det,mot,app,observations=None):
    rows=[]
    if observations is None:observations=observed_pairs(z,det,return_masks=True)
    for w,(n,pairs,x,rgb,target,known,ms) in enumerate(observations):
        caps=z['cap_masks'][w];events=z['events'][w];coord=z['coords'][w]
        anchors=np.max(np.where(ms[:,coord[:,0],coord[:,1]],np.arange(n)[:,None],-1),axis=0,initial=-1)
        appearance_reference=np.empty(0,bool);motion=np.empty(0,bool);img=np.empty(0,bool)
        if pairs:
            center=np.stack([np.argwhere(mask).mean(0) for mask in ms])
            compare=np.array(patches(center,pairs,matched_view['movies'][w,0],matched_view['empty']))
            motion=batch_scores(mot,np.array(x))<.5
            img=patch_scores(app,rgb,'full')<.5
            appearance_reference=patch_scores(app,compare,'full')<.5
        out=[float(n==4 and matched(ms,caps).all()),float(n)]
        for votes in (motion&img,motion&appearance_reference,target==0):
            count,part=components(n,[p for p,keep in zip(pairs,votes,strict=True) if keep])
            exact,iou,_=one_world(part,anchors,z['owner'][w],ms.sum((1,2)),
                                  (ms[:,None]&caps).sum((2,3)),(ms[:,None]&events).sum((2,3)),caps.sum((1,2)),events.sum((1,2)))
            out.extend([count,exact.all(),exact.mean(),iou.mean()])
        rows.append(out)
    return np.array(rows)


@torch.inference_mode()
def cell(root,c,method):
    home=root.parent;folder=root/f'cell-{c}'
    ids=json.loads((folder/'manifest.json').read_text())['ids'];assert len(ids)==16
    nets=[]
    for s in (0,1):
        if method=='current':net=load(home/'near-pair-fit',s,'near')
        else:
            net=DenseMotion().eval()
            net.load_state_dict(torch.load(home/'close-pair-paint/results'/f'{s}-{method}-6000.pt',weights_only=True,map_location='cpu'))
        nets.append((net,*readers(home,s)))
    data={}
    for ident in ids:
        with np.load(folder/f'{ident}.npz') as raw:
            scenes={}
            for q,t in product((0,1),repeat=2):
                prefix=f'{q}_{t}_';z={k:raw[prefix+k] for k in ('movies','cap_masks','empty','box','hopper','coords','owner','events')}
                z['departures']=[raw[prefix+f'depart{w}'] for w in range(8)]
                scenes[q,t]=z
                for s,(net,mot,app) in enumerate(nets):
                    v=evaluate_scene(z,scenes[0,t],net,mot,app)
                    if q==0:np.testing.assert_array_equal(v[:,2:6],v[:,6:10])
                    data.setdefault(f'{s}_{q}_{t}',[]).append(v)
            for q,name in product((0,1),('near','rigid')):
                im=raw[f'{q}_{name}_im'];support=raw[f'{q}_{name}_masks']
                for s,(net,_,_) in enumerate(nets):
                    ms=partition(net(torch.from_numpy(im[None])).numpy()[0],raw['foil_keep'])[0]
                    data.setdefault(f'{s}_{q}_{name}',[]).append(len(ms)==len(support) and matched(ms,support).all())
    np.savez_compressed(root/f'{method}-{c}.npz',ids=ids,**data)


def summarize(root,finished):
    rd=draws(4,16,451269);stats={};effects={};gates={};archive={}
    truth=1+np.array([i.bit_count() for i in range(8)])
    for method in (('current',*ARMS) if finished else ('current',)):
        fs=[np.load(root/f'{method}-{c}.npz') for c in range(4)]
        ids=np.concatenate([z['ids'] for z in fs]);assert (ids//1000000==451).all() and len(set(ids))==64
        np.testing.assert_array_equal(archive.setdefault('ids',ids),ids)
        for key in fs[0]:
            if key=='ids':continue
            a=np.concatenate([z[key] for z in fs])
            stem=key+'_'+method;archive[stem]=a
            if key.endswith(('rigid','near')):scores={'foil':a}
            else:
                scores={'caps':a[:,:,0].all(1)}
                for offset,label in [(2,'native'),(6,'reference'),(10,'departure')]:
                    scores[label+'_counts']=(a[:,:,offset]==truth).all(1)
                    scores[label+'_members']=a[:,:,offset+1].all(1)
                    scores[label+'_queries']=a[:,:,offset+2].mean(1)
            for label,obs in scores.items():
                k=stem+'_'+label;stats[k]=describe(obs,rd);archive[k]=obs
                if method!='current':
                    delta=describe(obs.astype(float)-archive[key+'_current_'+label],rd);effects[k]=delta
                    if label in ('native_members','foil'):
                        gates[k]=bool(delta[0]>=-.05) if key.split('_')[1]=='0' else bool(stats[k][0]>=.75)
    tag='final' if finished else 'baseline'
    np.savez_compressed(root/f'{tag}-layouts.npz',**archive)
    (root/f'{tag}.json').write_text(json.dumps(dict(systems=stats,effects=effects,gates=gates),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--method',choices=('current',*ARMS));p.add_argument('--finished',action='store_true')
    a=p.parse_args()
    if a.cell is None:summarize(a.root,a.finished)
    else:cell(a.root,a.cell,a.method)
