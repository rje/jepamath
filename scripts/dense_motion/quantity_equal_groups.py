"""Matched endpoint movies in which common motion gives equal-sized groups different identities."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import label,maximum_filter,center_of_mass
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
import torch
from dense_motion.quantity_density_exam import load_model
from dense_motion.quantity_flat_tiles import PALETTES


def materials(rng,n,cell,removal_rng=None,group_counts=None,require_distinct_motion=True):
    base_color,piece_color=PALETTES[cell];empty=np.full((128,128,3),base_color,dtype='u1')
    for _ in range(60):
        ratio=rng.uniform(.8,1.5,n);weights=rng.uniform(.7,1.4,n);areas=weights/weights.sum()*rng.uniform(200,330)
        extent=np.sqrt(areas*(ratio+1/ratio))*.5
        centers=[]
        for k in range(n):
            for _ in range(160):
                p=rng.uniform(20+extent[k]+5,108-extent[k]-5,size=2)
                if all(np.linalg.norm(p-q)>extent[k]+extent[j]+12 for j,q in enumerate(centers)):
                    centers.append(p);break
            else:break
        if len(centers)!=n:continue
        centers=np.array(centers);clips=[];labels=[];removed=[]
        for ng in (group_counts or (2,n//2)):
            groups=rng.permutation(np.repeat(np.arange(ng),n//ng));labels.append(groups)
            ang=rng.uniform(0,2*np.pi)+np.arange(ng)*2*np.pi/ng
            velocity=np.column_stack([np.cos(ang),np.sin(ang)])[groups]*5
            frames=[];reduced=[]
            selected=int(removal_rng.integers(ng)) if removal_rng is not None else None
            for amp in (0,.6,1,.6,0):
                canvas=Image.new('RGB',(384,384),base_color);draw=ImageDraw.Draw(canvas)
                if selected is not None:
                    other=canvas.copy();other_draw=ImageDraw.Draw(other)
                for idx,(pt,size,aspect) in enumerate(zip(centers+amp*velocity,areas,ratio)):
                    r=.5*np.sqrt(size*np.array([aspect,1/aspect]))
                    rect=tuple((3*np.r_[pt-r,pt+r]).round().astype(int))
                    draw.rectangle(rect,fill=piece_color)
                    if selected is not None and groups[idx]!=selected:other_draw.rectangle(rect,fill=piece_color)
                frame=np.asarray(canvas.resize((128,128),Image.Resampling.BOX));mask=abs(frame.astype('i2')-empty).max(-1)>10
                cc,num=label(mask,np.ones((3,3)))
                if num!=n or np.bincount(cc.ravel())[1:].min()<8:break
                frames.append(frame)
                if selected is not None:
                    after=np.asarray(other.resize((128,128),Image.Resampling.BOX))
                    differ=abs(frame.astype('i2')-after).max(-1)>10
                    changed=np.unique(cc[differ]);assert 0 not in changed and len(changed)==n//ng
                    assert np.array_equal(differ,np.isin(cc,changed))
                    assert np.array_equal(after[differ],empty[differ])
                    assert np.array_equal(after[np.any(frame!=after,axis=-1)],empty[np.any(frame!=after,axis=-1)])
                    reduced.append(after)
            if len(frames)!=5:break
            clips.append(frames);removed.append(reduced)
        if len(clips)==2:
            clips=np.array(clips)
            np.testing.assert_array_equal(clips[0,[0,4]],clips[1,[0,4]])
            np.testing.assert_array_equal(clips[:,0],clips[:,4])
            if require_distinct_motion and not np.any(clips[0,2]!=clips[1,2]):continue
            if removal_rng is not None:return clips,np.array(removed),empty
            return clips,np.array(labels),centers[:,::-1],empty
    return None


def partition(centers):
    if not len(centers[0]) or len({len(v) for v in centers})!=1:return None
    track=centers[0];start=track.copy();displacement=None
    for t,obs in enumerate(centers[1:],1):
        _,order=linear_sum_assignment(cdist(track,obs));track=obs[order]
        if t==2:displacement=track-start
    _,group=connected_components(cdist(displacement,displacement)<=2.5,directed=False)
    return group


@torch.inference_mode()
def run(home):
    gate=home/'quantity-world-exchange-median/decision.json'
    if not gate.exists() or not json.loads(gate.read_text())['qualified']:return
    torch.set_num_threads(1);root=home/'quantity-equal-groups';root.mkdir(exist_ok=True)
    rows=[]
    for cell,k in np.ndindex(4,2):
        ident=800000000+10000*cell+k;rng=np.random.default_rng([800,cell,k]);row=dict(ident=ident,cell=cell);blocks={}
        results=[]
        for n in (6,8):
            group=materials(rng,n,cell)
            if group is None:break
            clips,truth,positions,empty=group
            blocks[f'clips{n}']=clips;blocks[f'truth{n}']=truth;blocks[f'positions{n}']=positions
            signal=abs(clips.astype('i2')-empty).max(-1).clip(0,48).astype('f')/48
            scores=[]
            for seed in (0,1):
                heat=load_model(home/'quantity-context-density','context',seed)(torch.tensor(signal.reshape(-1,1,128,128))).square()[:,0].numpy().reshape(2,5,128,128)
                hits=[]
                for i,arm in enumerate(heat):
                    obs=[]
                    for frame in arm:
                        mask=(maximum_filter(frame,5)==frame)&(frame>=.4)
                        cc,num=label(mask,np.ones((3,3)));obs.append(np.array(center_of_mass(mask,cc,range(1,num+1))).reshape(-1,2))
                    modes=[]
                    for play in (obs,[obs[0]]*5):
                        pred=partition(play);ok=False
                        if pred is not None and len(pred)==n:
                            dist=cdist(play[0],positions);a,b=linear_sum_assignment(dist)
                            expected=truth[i][b]
                            ok=dist[a,b].max()<=3 and np.array_equal(pred[:,None]==pred,expected[:,None]==expected)
                        modes.append(bool(ok))
                    hits.append(modes)
                scores.append(hits)
            results.append(scores)
        row['admitted']=len(results)==2
        if row['admitted']:
            row['hits']=results
            np.savez_compressed(root/f'{ident}.npz',**blocks)
        rows.append(row)
    kept=[r for r in rows if r['admitted']];coverage=np.bincount([r['cell'] for r in kept],minlength=4)
    joint=np.mean([np.all(r['hits'],axis=2) for r in kept],axis=0) if kept else np.zeros((2,2,2))
    d=dict(physical=bool(np.all(coverage>0)),qualified=bool(coverage.min()>0 and joint[...,0].min()>=.75),
           per_palette=coverage.tolist(),axes='total six or eight, seed, genuine or repeated still',joint=joint.tolist(),rows=rows)
    (root/'pilot.json').write_text(json.dumps(d,indent=2)+'\n')
    print('motion materials',coverage,'paired partitions',joint)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);run(p.parse_args().home.resolve())
