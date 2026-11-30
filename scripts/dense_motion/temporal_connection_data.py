"""Freeze matched image embeddings across five tracked views and count physically labeled pairs."""
from pathlib import Path
from itertools import product
from collections import Counter
import argparse
import json
import numpy as np
import torch
from dense_motion.mixed_paint_lesson_data import paints
from dense_motion.mixed_paint_lesson_score import networks
from dense_motion.four_cap_transfer import build_chain,observed_pairs,patches,batch_scores,Reject,pairs_from_masks
from dense_motion.appearance_lesson_fit import inputs
from dense_motion.single_cue_data import REGIMES


@torch.inference_mode()
def encode(app,raw):
    hidden=app[:-1];x=inputs(torch.from_numpy(np.stack(raw)),'full')
    views=[hidden(x.flip(d) if d else x) for d in ((),(-1,),(-2,),(-1,-2))]
    prob=torch.stack([app[-1](v).sigmoid() for v in views]).mean(0)
    logits=torch.logit(prob.clamp(1e-6,1-1e-6)).clamp(-12,12)/4
    return torch.cat((logits,torch.stack(views).mean(0).asinh()),1).numpy()


def freeze_scene(z,det,mot,app,appearance=None,*,include_trajectory=False,proposal_masks=None):
    image=z if appearance is None else appearance
    records=[];raw=[];offset=0;trajectories=[]
    source=(observed_pairs(z,det,return_masks=True) if proposal_masks is None else pairs_from_masks(z,proposal_masks,return_masks=True))
    for w,(n,pairs,x,initial,y,known,masks) in enumerate(source):
        if include_trajectory:
            coords=np.asarray(x,dtype=np.float32).reshape(-1,9,4,3)[:,:5,:2,:2].copy()
            trajectories.append(coords)
        if not pairs:
            records.append((n,pairs,x,y,known,masks,None,None));continue
        motion=batch_scores(mot,np.array(x))
        centers=np.array([np.argwhere(m).mean(0) for m in masks]);available=np.ones((len(pairs),5),bool)
        if appearance is not None:initial=patches(centers,pairs,image['movies'][w,0],image['empty'])
        for i,(a,b) in enumerate(pairs):
            anchor=(centers[a]+centers[b])/2
            raw.append(initial[i])
            for t in range(1,5):
                feat=x[i][t,:2];valid=bool(feat[:,2].all());available[i,t]=valid
                native=patches(32*feat[:,:2].astype(float)+anchor,[(0,1)],image['movies'][w,t],image['empty'])[0] if valid else initial[i]
                raw.append(native)
        sl=slice(offset,offset+5*len(pairs));offset=sl.stop
        records.append((n,pairs,motion,y,known,masks,available,sl))
    features=np.concatenate([encode(app,raw[i:i+384]) for i in range(0,len(raw),384)]) if raw else []
    for w,(n,pairs,motion,y,known,masks,avail,sl) in enumerate(records):
        obs=np.asarray(features[sl]).reshape(-1,5,49) if sl is not None else np.empty((0,5,49),np.float32)
        row=(n,pairs,motion,y,known,masks,avail,obs)
        yield (*row,trajectories[w]) if include_trajectory else row


@torch.inference_mode()
def prepare(root,c):
    dest=root/'train';dest.mkdir(exist_ok=True,parents=True);study=root.parent/'mixed-paint-lesson'
    nets=[networks(study,s,False) for s in (0,1)]
    banks=[dict(key=[],motion=[],features=[],available=[],y=[]) for _ in nets];ids=[];bad=Counter()
    totals=np.zeros((2,3,4),int)
    for rank in range(48):
        rng=np.random.default_rng(463913+100*c+rank);scale=rng.uniform(.75,1.25);strength=rng.uniform(.35,1)
        _,patterns=paints(c+22,rank);group=(rank+c)%3
        paint=(None,patterns[rank%2],patterns[2+rank%2])[group]
        shape=('straight','bend')[(rank//3+c)%2]
        for at in range(1000):
            ident=463000000+c*200000+rank*1000+at
            try:
                films=[build_chain(ident,c,rank,scale,touch,4,nudge=nudge,graph=shape,nudge_scale=strength,paint_override=paint) for touch,nudge in REGIMES[:3]]
                np.testing.assert_array_equal(films[0]['movies'][:,0],films[1]['movies'][:,0])
                np.testing.assert_array_equal(films[2]['movies'][:,0],np.broadcast_to(films[2]['movies'][0,0],films[2]['movies'][:,0].shape))
                break
            except Reject as err:bad[str(err)]+=1
        else:raise RuntimeError((c,rank,bad))
        ids.append(ident)
        for s,(det,mot,apps) in enumerate(nets):
            bank=banks[s]
            for g,film in enumerate(films):
                for w,(_,pairs,motion,y,_,_,avail,feats) in enumerate(freeze_scene(film,det,mot,apps['start'])):
                    if not pairs:continue
                    valid=np.isfinite(y);totals[s,g]+=[len(y),int(valid.sum()),int(valid.sum() and avail[valid].all(1).sum()),int((y[valid]==0).sum())]
                    bank['key'].extend([[ident,g,w,i,j,group] for (i,j),ok in zip(pairs,valid,strict=True) if ok])
                    bank['motion'].extend(motion[valid]);bank['features'].extend(feats[valid]);bank['available'].extend(avail[valid]);bank['y'].extend(y[valid])
        print(c,rank,ident,sum(bad.values()),flush=True)
    for s,bank in enumerate(banks):
        assert set(np.asarray(bank['key'])[:,0])<=set(ids)
        np.savez_compressed(dest/f'{c}-{s}.npz',ids=ids,**bank)
    (dest/f'audit-{c}.json').write_text(json.dumps(dict(ids=ids,counts=totals.tolist(),rejects=bad))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('cell',type=int);a=p.parse_args();prepare(a.root,a.cell)
