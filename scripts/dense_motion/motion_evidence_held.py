"""Measure whether a learned motion veto preserves physically verified groups."""
import argparse
import gzip
import json
import pickle
from functools import partial
from pathlib import Path

import numpy as np
import torch

from dense_motion.appearance_lesson_fit import model as appearance
from dense_motion.binding_curves_fit import BindingModel
from dense_motion.cap_support_probe import changed_masks, locations
from dense_motion.connector_coat_data import painted_owners
from dense_motion.connector_coat_score import scores, bounds
from dense_motion.direct_connection_held import raw_track, components
from dense_motion.direction_curriculum_score import batch_scores
from dense_motion.repaint_center_data import center, settings, coatings
from dense_motion.visible_connector_pilot import model, build_chain, pairs_from_masks, window, Reject


def film(ident, c, rank, n, paint, coat, edit=False, *, regime):
    return build_chain(ident, c, rank, (.85, 1.15)[(rank//2+c)%2], regime != 0, n,
        graph=('bend', 'branch')[(rank+c)%2] if n == 4 else None, nudge=regime == 1,
        nudge_scale=(.48, 1.)[(rank//3+c)%2], cap_evidence=True, track_evidence=True,
        end_departures=True, paint_override=paint, link_paint=coat, require_cap_visibility=not edit)


def load(net, path):
    net.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return net.eval()


@torch.inference_mode()
def collect(root, c, fold):
    home = root.parent
    cuts = json.loads((home/'center-readout-481/thresholds.json').read_text())
    readers = [(load(model(), home/'repaint-centers/results'/f'{s}-varied-2000.pt'), cuts[str(s)]['centroid']['threshold'],
                load(appearance(), home/'direct-connection-489/results'/f'{s}-colift-8000.pt')) for s in (0, 1)]
    for rank in range(fold, 16, 2):
        n = 3+(rank//4+c)%2
        paint = settings(c+101, rank, n, True)
        for attempt in range(1000):
            ident = 497000000+c*200000+rank*1000+attempt
            coats = coatings(ident, c, rank, True)
            try:
                films = {(r, q): film(ident, c, rank, n, paint, coat, regime=r) for r in range(3) for q, coat in enumerate(coats)}
                break
            except Reject:
                continue
        else:
            raise RuntimeError((c, rank))
        records = []
        for r in range(3):
            own = np.array([painted_owners(films[r,q], ident, c, rank, paint, coat, partial(film, regime=r))
                            for q, coat in enumerate(coats)])
            for q in (0, 1):
                z = films[r,q]
                frames = z['movies'].reshape(-1,128,128,3)
                keep = window(z)
                reverse = dict(z, movies=z['movies'][:,::-1].copy(), departures=z['end_departures'], cap_masks=z['track_masks'][:,-1])
                for s, (mark, cut, read) in enumerate(readers):
                    heat = mark(torch.from_numpy(frames))[:,0].sigmoid().numpy()
                    masks = [changed_masks(f,z['empty'],keep,locations(h,keep,'centroid',cut)) for f,h in zip(frames, heat)]
                    order = np.arange(len(masks)).reshape(-1,5)[:,::-1].ravel()
                    for d,(view,seq) in enumerate(((z,masks),(reverse,[masks[i] for i in order]))):
                        for w,(k,pair,x,initial,y,_,ms) in enumerate(pairs_from_masks(view,seq,return_masks=True)):
                            tr = own[q,d,w].copy()
                            if (own[:,:,w] != tr).any() or len(set(tr)) != len(view['departures'][w]):
                                tr[:] = -1
                            caps = view['cap_masks'][w]
                            ys, xs = np.array([center(m) for m in caps]).T
                            anchor = np.max(np.where(ms[:,ys,xs],np.arange(k)[:,None],-1),axis=0,initial=-1)
                            raw, av = raw_track(view,w,pair,x,initial,ms)
                            prob = np.zeros(av.shape)
                            if av.any():
                                prob[av] = np.clip(scores(read,raw[av],'full'), 1/(1+np.exp(12)), 1/(1+np.exp(-12)))
                            records.append((r,q,s,d,w,k,np.asarray(pair,int).reshape(-1,2),np.asarray(x,np.float32).reshape(-1,9,4,3),
                                            prob.sum(1)/av.sum(1),np.asarray(y),anchor,(ms[:,None]&caps).sum((2,3)),caps.sum((1,2)),tr))
        out = root/f'{ident}.pkl.gz'
        tmp = out.with_suffix('.partial')
        with gzip.open(tmp, 'wb', compresslevel=1) as f:
            pickle.dump(records, f, protocol=5)
        tmp.replace(out)
        print(c, rank, ident, flush=True)


@torch.inference_mode()
def score(root):
    readers = []
    for s in (0,1):
        base = BindingModel('raw')
        base.load_state_dict(torch.load(root.parent/'turn-nudge/results'/f'{s}-both.pt',map_location='cpu',weights_only=True)['motion'])
        readers.append([base.eval()] + [load(BindingModel('raw'),root.parent/'motion-evidence-496/results'/f'{s}-{a}-8000.pt')
                                       for a in ('shared','evidence')])
    rows = []
    ids = sorted(root.glob('497*.pkl.gz'))
    assert len(ids) == 64
    for file in ids:
        ident = int(file.name.split('.')[0])
        with gzip.open(file,'rb') as f:
            records = pickle.load(f)
        for s,nets in enumerate(readers):
            rr = [row for row in records if row[2] == s]
            xx = np.concatenate([row[7] for row in rr])
            probs = np.array([batch_scores(net,xx) for net in nets])
            offset = 0
            for r,q,_,d,w,k,pair,x,app,y,anchor,ov,area,tr in rr:
                veto = probs[:,offset:offset+len(x)] >= .5
                offset += len(x)
                physical = (tr>=0).all()
                for m,join in enumerate([app<.5,*[(app<.5)&~v for v in veto],y==0]):
                    count, groups = components(k,pair[join])
                    query = np.zeros(len(tr),bool)
                    if physical and k:
                        cover = (groups[anchor.clip(min=0),None] == groups) @ ov >= .5*area
                        query = (anchor>=0) & (cover == (tr[:,None]==tr)).all(1)
                    rows.append([ident,r,q,s,d,w,m,count,len(set(tr)) if physical else -1,
                                 query.sum(),len(tr),int(join.sum()),len(join),int(physical)])
            assert offset == len(xx)
    rows = np.array(rows)
    np.savez_compressed(root/'rows.npz',rows=rows)
    layouts = np.unique(rows[:,0])
    boot = np.random.default_rng(497).integers(64,size=(10000,64))
    stat, gate = {}, {}
    for s in (0,1):
        adequate, improvement = [], []
        for r,q in np.ndindex(3,2):
            bank = []
            for m,name in enumerate(('appearance','original','shared','evidence','removal')):
                b = rows[(rows[:,1]==r)&(rows[:,2]==q)&(rows[:,3]==s)&(rows[:,6]==m)]
                obs = []
                for i in layouts:
                    a = b[b[:,0]==i]
                    assert len(a)==2*2**(int(a[0,10])-1)
                    count = a[:,7]==a[:,8]
                    joint = count & (a[:,9]==a[:,10])
                    obs.append([joint.all(),count.all(),joint[a[:,4]==0].all(),joint[a[:,4]==1].all(),
                                joint.mean(),(a[:,9]/a[:,10]).mean(),a[:,13].all(),a[:,11].sum()/max(a[:,12].sum(),1)])
                matrix = np.array(obs)
                bank.append(matrix[:,0])
                stat[f'{s}_{r}_{q}_{name}'] = {k:bounds(v,boot) for k,v in zip(
                    ('joint','count','forward','reverse','per_world','per_query','verified','join_rate'),matrix.T)}
            delta = bounds(bank[3]-bank[2],boot)
            stat[f'{s}_{r}_{q}_delta'] = delta
            if r < 2:
                adequate.append(bank[3].mean()>=.75)
                improvement.append((delta[0]>=.05 and delta[1]>0) if (r,q)==(0,1) else delta[0]>=-.05)
        gate[s] = dict(adequate=all(adequate), improvement=all(improvement))
    (root/'final.json').write_text(json.dumps(dict(systems=stat,gates=gate),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--cell',type=int)
    p.add_argument('--fold',type=int,choices=(0,1))
    a=p.parse_args()
    if a.cell is None:
        score(a.root)
    else:
        collect(a.root,a.cell,a.fold)
