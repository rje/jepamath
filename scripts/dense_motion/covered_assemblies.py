"""Present two covered physical stocks to the prior frozen spatial memory."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.three_cap_assembly import build,load,partition,window,Reject
from dense_motion.two_groups import scene,render_rows,rotation
from dense_motion.crowded_binding_data import candidates
from dense_motion.appearance_lesson_data import patches
from dense_motion.binding_curves_fit import BindingModel
from dense_motion.appearance_lesson_fit import model
from dense_motion.assembly_score import components
from dense_motion.direction_curriculum_score import batch_scores
from dense_motion.appearance_lesson_score import scores as patch_scores


def stock(ident,c,rank,trace=False,matched_sites=False,paint_override=None,endpoint_masks=False):
    b=scene(ident,c);scale=(.85,1.15)[rank%2];height=.009*scale
    lids=[(np.array([x,0.]),np.array([.067,.108])) for x in (-.073,.073)]
    sites=[build(ident,c,rank,scale=scale,matched=True,touching=j==(rank//2)%2,
                 common_motion=j!=(rank//2)%2,outward=True,site=j,paint_override=paint_override) for j in range(2)]
    g=[z.pop('geometry') for z in sites]
    if matched_sites:
        donor=(rank//4)%2
        # The donor and scene type are crossed in each eight-layout block.
        shift=lids[1-donor][0]-lids[donor][0]
        g[1-donor]=[[[(p+shift,e,col,theta) for p,e,col,theta in stage] for stage in stages] for stages in g[donor]]
        limit=np.asarray(b.scene.box.inner_size)/2-.004
        for world in g[1-donor]:
            for stage in world:
                if any(np.any(abs(p)+abs(rotation(a))@e>limit) for p,e,_,a in stage):raise Reject('translated wall')
    closed=render_rows(b,[[]],height,lids)[0]
    all_closed=render_rows(b,[g[0][w][0]+g[1][v][0] for w,v in product(range(4),repeat=2)],height,lids)
    if np.any(all_closed!=closed):raise Reject('closed stock leaks')
    movies=[];refs=[];anchors=[];endpoint_evidence=[]
    for j in (0,1):
        # The hidden site stays in its initial pose until it is seen again.
        hidden=1-j;open_rows=[stage for stages in g[j] for stage in stages]
        clean=render_rows(b,open_rows,height,[lids[hidden]])
        for other in range(4):
            both=render_rows(b,[row+g[hidden][other][0] for row in open_rows],height,[lids[hidden]])
            if np.any(clean!=both):raise Reject('occluded stock leaks during visit')
        movies.append(clean.reshape(4,5,128,128,3))
        if matched_sites:
            without=render_rows(b,[stage[:a]+stage[a+1:] for stage in open_rows for a in range(3)],height,[lids[hidden]])
            masks=abs(clean[:,None].astype(np.int16)-without.reshape(20,3,128,128,3)).max(-1)>10
            if (masks.sum((-1,-2))<12).any() or (masks.sum(1)>1).any():raise Reject('translated cap visibility')
        if endpoint_masks:
            stages=[world[t] for world in g[j] for t in (0,4)]
            stripped=render_rows(b,[stage[:i]+stage[i+1:] for stage in stages for i in range(3)],height,[lids[hidden]])
            images=movies[-1][:,[0,4],None].astype(np.int16)
            endpoint_evidence.append(abs(images-stripped.reshape(4,2,3,128,128,3)).max(-1)>10)
        if trace:
            refs.append(render_rows(b,[[]],height,[lids[hidden]])[0])
            removed=render_rows(b,[stages[0][:a]+stages[0][a+1:] for stages in g[j] for a in range(3)],height,[lids[hidden]])
            masks=abs(movies[-1][:,0,None].astype(np.int16)-removed.reshape(4,3,128,128,3)).max(-1)>10
            anchors.extend([[np.argwhere(mask).mean(0) if mask.any() else (np.nan,np.nan) for mask in row] for row in masks])
    result=dict(refs=np.asarray(refs),anchors=np.asarray(anchors),movies=np.array(movies),closed=closed,empty=sites[0]['empty'],box=sites[0]['box'],hopper=sites[0]['hopper'])
    if endpoint_masks:
        result['endpoint_masks']=np.array(endpoint_evidence)
    return result


def excursions(frames,closed):
    delta=abs(frames.astype(np.int16)-closed).max(-1)>10;active=delta.sum((1,2))>=12
    boundaries=np.diff(np.r_[False,active,False].astype(int))
    starts=np.flatnonzero(boundaries==1);ends=np.flatnonzero(boundaries==-1)
    return [(frames[a:b],np.argwhere(delta[a:b].any(0)).mean(0)) for a,b in zip(starts,ends,strict=True)]


@torch.inference_mode()
def visible_tracks(z,det):
    # The scanner sees RGB input with closed intervals, independently of the later
    # history labels. Cache each deterministic excursion measurement for replay.
    seq=[z['closed']]
    for movie in z['movies'].reshape(8,5,128,128,3):
        seq.extend(movie[[0,1,2,3,4,3,2,1,0]]);seq.append(z['closed'])
    clips=excursions(np.stack(seq),z['closed'])
    if len(clips)!=8 or any(len(v)!=9 for v,_ in clips):raise Reject('excursion boundaries')
    frames=np.concatenate([v[:5] for v,_ in clips]);xy=np.stack([p for _,p in clips])
    ch=abs(frames.astype(np.int16)-z['closed']).max(-1)>10
    centers=[]
    for logits,delta in zip(det(torch.from_numpy(frames)).numpy(),ch,strict=True):
        regions=partition(logits,window(z))[0];regions=regions[(regions&delta).sum((1,2))>=.5*regions.sum((1,2))]
        centers.append(np.array([np.argwhere(m).mean(0) for m in regions]).reshape(-1,2))
    tracks=[]
    for o in range(8):
        ps=centers[o*5:o*5+5];loc=np.full((5,max(map(len,ps)),2),np.nan)
        for k,p in enumerate(ps):loc[k,:len(p)]=p
        tracks.append(loc)
    return tracks,frames[::5],xy


@torch.inference_mode()
def observe(z,det,mot,app):
    return read_visits(z,*visible_tracks(z,det),mot,app)


@torch.inference_mode()
def read_visits(z,tracks,starts,xy,mot,app):
    pred=[];counts=[]
    for o,loc in enumerate(tracks):
        n,pairs,x=candidates(loc,16);counts.append(n)
        if pairs:
            rgb=patches(loc[0],pairs,starts[o],z['empty'])
            m=batch_scores(mot,np.array(x))<.5;a=patch_scores(app,np.array(rgb),'full')<.5
            edges=[e for e,ok in zip(pairs,m&a,strict=True) if ok]
        else:edges=[]
        pred.append(components(n,edges)[0])
    return np.array(pred),xy,np.array(counts)


def pack(root,c):
    home=root.parent
    det=[load(home/'near-pair-fit',s,'near') for s in (0,1)];nets=[]
    for s in (0,1):
        mot=BindingModel('raw').eval();app=model().eval()
        for net,folder,arm in [(mot,'assembly-lesson','observed'),(app,'connector-appearance','full')]:
            net.load_state_dict(torch.load(home/folder/'results'/f'{s}-{arm}.pt',map_location='cpu',weights_only=True))
        nets.append((mot,app))
    ids=[];data=[];bad=Counter()
    for rank in range(16):
        for at in range(2000):
            ident=431000000+200000*c+rank*1000+(at//1000)*70000+at%1000
            try:z=stock(ident,c,rank);break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((c,rank,bad))
        if rank==0:np.savez_compressed(root/f'example-{c}.npz',**z)
        ids.append(ident);data.append([observe(z,det[s],*nets[s]) for s in (0,1)])
    np.savez_compressed(root/f'cell-{c}.npz',ids=ids,counts=[[v[0] for v in x] for x in data],
                        locations=[[v[1] for v in x] for x in data],native=[[v[2] for v in x] for x in data])
    (root/f'render-{c}.json').write_text(json.dumps(dict(rejected=bad))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('c',type=int);a=p.parse_args();pack(a.root,a.c)
