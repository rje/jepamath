"""Score a direct-connection lesson on fresh tracks and all physical lift assignments."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.cap_support_probe import changed_masks, locations
from dense_motion.assembly_score import components
from dense_motion.connector_coat_data import label_graph, painted_owners
from dense_motion.connector_coat_score import system, scores, bounds
from dense_motion.four_cap_transfer import patches
from dense_motion.marked_lift import render
from dense_motion.repaint_center_data import center
from dense_motion.visible_connector_pilot import coatings, Reject, model, pairs_from_masks, settings, window


def raw_track(z, w, pairs, x, initial, masks):
    raw = np.zeros((len(pairs),5,6,16,24),np.uint8)
    avail = np.zeros((len(pairs),5),bool)
    pos = np.array([np.argwhere(m).mean(0) for m in masks])
    for i,(a,b) in enumerate(pairs):
        mid = (pos[a]+pos[b])/2
        raw[i,0] = initial[i]
        avail[i,0] = True
        for t in range(1,5):
            feat=x[i][t,:2]
            if feat[:,2].all():
                raw[i,t]=patches(32*feat[:,:2].astype(float)+mid,[(0,1)],z['movies'][w,t],z['empty'])[0]
                avail[i,t]=True
    return raw, avail


@torch.inference_mode()
def collect(root,c,panel=490):
    home=root.parent;cuts=json.loads((home/'center-readout-481/thresholds.json').read_text())
    nets=[]
    for s in (0,1):
        mark=model().eval()
        mark.load_state_dict(torch.load(home/'repaint-centers/results'/f'{s}-varied-2000.pt',map_location='cpu',weights_only=True))
        nets.append((mark,cuts[str(s)]['centroid']['threshold']))
    for rank in range(32 if panel==491 else 16):
        n=3+(rank//4+c)%2;paint=settings(c+101,rank,n,True)
        for attempt in range(1000):
            ident=panel*1000000+c*200000+rank*1000+attempt;coats=coatings(ident,c,rank,True)
            try:
                films=[render(ident,c,rank,n,paint,coat) for coat in coats];break
            except Reject:pass
        else:raise ValueError((c,rank))
        truth=np.array([painted_owners(z,ident,c,rank,paint,coat) for z,coat in zip(films,coats)])
        bank={}
        for q,z in enumerate(films):
            frames=z['movies'].reshape(-1,128,128,3);keep=window(z)
            rev=dict(z,movies=z['movies'][:,::-1].copy(),departures=z['end_departures'],cap_masks=z['track_masks'][:,-1])
            for s,(mark,cut) in enumerate(nets):
                heat=mark(torch.from_numpy(frames))[:,0].sigmoid().numpy()
                ms=[changed_masks(f,z['empty'],keep,locations(h,keep,'centroid',cut)) for f,h in zip(frames,heat)]
                ix=np.arange(len(ms)).reshape(-1,5)[:,::-1].ravel()
                for d,(view,seq) in enumerate(((z,ms),(rev,[ms[i] for i in ix]))):
                    for w,(k,pairs,x,initial,y,_,mask) in enumerate(pairs_from_masks(view,seq,return_masks=True)):
                        cap=view['cap_masks'][w];ys,xs=np.array([center(m) for m in cap]).T
                        anchor=np.max(np.where(mask[:,ys,xs],np.arange(k)[:,None],-1),axis=0,initial=-1)
                        owner=truth[q,d,w].copy()
                        if (truth[:,:,w]!=owner).any() or len(set(owner))!=len(view['departures'][w]):owner[:]=-1
                        raw,avail=raw_track(view,w,pairs,x,initial,mask)
                        meta=dict(pair=np.asarray(pairs,int).reshape(-1,2),rgb=raw,avail=avail,y=y,anchor=anchor,ov=(mask[:,None]&cap).sum((2,3)),area=cap.sum((1,2)),truth=owner)
                        bank.update({f'{s}_{q}_{d}_{w}_{k}':v for k,v in meta.items()})
        np.savez_compressed(root/f'{ident}.npz',**bank)
        print(c,rank,ident,flush=True)


def score(root,s,trained,panel=490):
    nets={'start':system(root,s,'varied')}
    if trained:
        for arm in ('colift','direct'):
            from dense_motion.appearance_lesson_fit import model as appearance_model
            net=appearance_model().eval();net.load_state_dict(torch.load(root.parent/'direct-connection-489/results'/f'{s}-{arm}-8000.pt',map_location='cpu',weights_only=True));nets[arm]=net
    files=sorted(root.glob(f'{panel}*.npz'));total=len(files);assert total==(128 if panel==491 else 64)
    hist={}; count_metrics={}; sizes=[]; verified=[]
    for file in files:
        layout_ok=True
        with np.load(file) as z:
            for q in (0,1):
                pre=f'{s}_{q}_'
                keys=sorted(k[:-4] for k in z.files if k.startswith(pre) and k.endswith('_rgb'))
                rows=[{k:z[g+'_'+k] for k in ('rgb','avail','pair','y','anchor','ov','area','truth')} for g in keys]
                raw=np.concatenate([r['rgb'] for r in rows]);av=np.concatenate([r['avail'] for r in rows])
                votes={'removal':np.concatenate([r['y']==0 for r in rows])}
                for arm,net in nets.items():
                    prob=np.zeros(av.shape)
                    if av.any():prob[av]=np.clip(scores(net,raw[av],'full'),1/(1+np.exp(12)),1/(1+np.exp(-12)))
                    votes[arm+'_single']=prob[:,0]<.5;votes[arm+'_pooled']=prob.sum(1)/av.sum(1)<.5
                observed = np.array([len(set(r['truth'])) if np.all(r['truth'] >= 0) else -1 for r in rows])
                layout_ok=layout_ok and np.all(observed>=0)
                n_caps = len(rows[0]['truth'])
                if q == 0:
                    sizes.append(n_caps)
                indices = {tuple(map(int,key.split('_')[2:])):i for i,key in enumerate(keys)}
                releases = [(i, indices[d,w|(1<<b)]) for (d,w),i in indices.items()
                            for b in range(n_caps-1) if not w & (1<<b)]
                ix, jx = np.array(releases).T
                known = (observed[ix] >= 0) & (observed[jx] >= 0)
                assert np.all((observed[jx]-observed[ix])[known] == 1)
                for arm,join in votes.items():
                    offset=0;hit=[];pred=[]
                    for r in rows:
                        end=offset+len(r['pair'])
                        pred.append(components(len(r['ov']),r['pair'][join[offset:end]])[0])
                        hit.append(label_graph(len(r['ov']),r['pair'],join[offset:end],r['anchor'],r['ov'],r['area'],r['truth']));offset=end
                    key=f'{q}_{arm}'
                    hist.setdefault(key,[]).append(float(all(hit)))
                    pred=np.asarray(pred)
                    exact=pred==observed
                    metrics=dict(all_counts=exact.all(), counts_and_grouping=exact.all() and all(hit),
                                 exact_world=exact.mean(), both_counts=(exact[ix]&exact[jx]).mean(),
                                 rise_by_one=(((pred[jx]-pred[ix])==1)&known).mean(),
                                 joined=all(exact[indices[d,0]] for d in (0,1)),
                                 released=all(exact[indices[d,(1<<(n_caps-1))-1]] for d in (0,1)))
                    for name,val in metrics.items():count_metrics.setdefault(f'{key}_{name}',[]).append(float(val))
        verified.append(bool(layout_ok))
    rd=np.random.default_rng(panel*1000+418).integers(total,size=(10000,total))
    stats={k:bounds(np.array(v),rd) for k,v in hist.items()};out=dict(systems=stats)
    if trained:
        effects={q:bounds(np.array(hist[f'{q}_direct_pooled'])-hist[f'{q}_colift_pooled'],rd) for q in (0,1)}
        out.update(effects=effects,passed=bool(stats['1_direct_pooled'][0]>=.75 and effects[1][0]>=.05 and effects[1][1]>0 and effects[0][0]>=-.05))
    tag='final' if trained else 'baseline'
    summary={}
    for n in (0,3,4):
        take=(np.asarray(sizes)==n) if n else np.ones(len(files),bool)
        draws=np.random.default_rng(490418+n).integers(take.sum(),size=(10000,take.sum()))
        summary[str(n)]={key:bounds(np.asarray(v)[take],draws) for key,v in count_metrics.items()}
    if panel==491 and trained:
        ident=np.array([int(f.stem) for f in files]);camera=(ident%1000000)//200000;rank=(ident%200000)//1000
        scale=(rank//2+camera)%2
        out['verified_layouts']=int(sum(verified))
        out['strata']={}
        for feature,classes in [('scale',scale),('camera',camera)]:
            for value in np.unique(classes):
                mask=classes==value
                out['strata'][f'{feature}_{value}']={k:float(np.mean(np.array(v)[mask])) for k,v in count_metrics.items() if k.endswith('counts_and_grouping')}
        out['absolute_confirmation']={}
        for arm in ('start','colift','direct'):
            values=[summary['0'][f'{q}_{arm}_pooled_counts_and_grouping'] for q in (0,1)]
            sub=[summary[str(n)][f'{q}_{arm}_pooled_counts_and_grouping'][0] for q in (0,1) for n in (3,4)]
            out['absolute_confirmation'][arm]=bool(min(v[0] for v in values)>=.75 and min(v[1] for v in values)>=.70 and min(sub)>=.65)
    (root/f'counts-{tag}-{s}.json').write_text(json.dumps(summary,indent=2)+'\n')
    np.savez_compressed(root/f'counts-{tag}-{s}-layouts.npz',ids=[int(f.stem) for f in files],n=sizes,**count_metrics)
    (root/f'{tag}-{s}.json').write_text(json.dumps(out,indent=2)+'\n')
    np.savez_compressed(root/f'{tag}-{s}-layouts.npz',ids=[int(f.stem) for f in files],**hist)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--cell',type=int);g.add_argument('--seed',type=int);p.add_argument('--trained',action='store_true');p.add_argument('--panel',type=int,choices=(490,491),default=490);a=p.parse_args()
    if a.cell is not None:collect(a.root,a.cell,a.panel)
    else:score(a.root,a.seed,a.trained,a.panel)
