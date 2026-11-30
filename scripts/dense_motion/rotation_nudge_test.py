"""Independently cross nudge strength and common rotation at identical initial poses."""
import argparse,json
from collections import Counter
from functools import partial
from pathlib import Path
import numpy as np
import torch
from dense_motion.motion_evidence_held import (load,model,settings,coatings,appearance,build_chain,Reject,painted_owners,window,
    locations,changed_masks,pairs_from_masks,center,raw_track,scores,components,BindingModel,batch_scores,bounds)
from dense_motion.connector_coat_data import label_graph
from dense_motion.motion_range_trace import spread


def film(ident,c,rank,n,paint,coat,edit=False,*,strength,turn):
    return build_chain(ident,c,rank,(.85,1.15)[(rank//2+c)%2],True,n,
        graph=('bend','branch')[(rank+c)%2] if n==4 else None,nudge=True,nudge_scale=(.48,1.)[strength],turn_scale=turn,
        cap_evidence=True,track_evidence=True,end_departures=True,paint_override=paint,link_paint=coat,require_cap_visibility=not edit)


@torch.inference_mode()
def collect(root,c,fold):
    home=root.parent;cuts=json.loads((home/'center-readout-481/thresholds.json').read_text())
    radii=json.loads((home/'cap-surface-flow/thresholds.json').read_text())
    readers=[(load(model(),home/'repaint-centers/results'/f'{s}-varied-2000.pt'),cuts[str(s)]['centroid']['threshold'],
              load(appearance(),home/'direct-connection-489/results'/f'{s}-colift-8000.pt'),
              load(BindingModel('raw'),home/'motion-evidence-496/results'/f'{s}-evidence-8000.pt')) for s in (0,1)]
    rows=[];rejected=Counter()
    for rank in range(fold,16,2):
        n=3+(rank//4+c)%2;paint=settings(c+101,rank,n,True)
        for attempt in range(1000):
            ident=499000000+c*200000+rank*1000+attempt;coats=coatings(ident,c,rank,True)
            try:
                films={(q,g,t):film(ident,c,rank,n,paint,coats[q],strength=g,turn=t) for q,g,t in np.ndindex(2,2,2)}
                break
            except Reject as exc:rejected[str(exc)]+=1
        else:raise RuntimeError((c,rank,rejected))
        for q,g,t in np.ndindex(2,2,2):
            np.testing.assert_array_equal(films[q,0,0]['movies'][:,0],films[q,g,t]['movies'][:,0])
        ref=np.array([[[painted_owners(films[q,g,t],ident,c,rank,paint,coats[q],partial(film,strength=g,turn=t)) for t in (0,1)] for g in (0,1)] for q in (0,1)])
        for q,g,t in np.ndindex(2,2,2):
            z=films[q,g,t];flat=z['movies'].reshape(-1,128,128,3);keep=window(z)
            reverse=dict(z,movies=z['movies'][:,::-1].copy(),departures=z['end_departures'],cap_masks=z['track_masks'][:,-1])
            for s,(mark,cut,read,mot) in enumerate(readers):
                heat=mark(torch.from_numpy(flat))[:,0].sigmoid().numpy()
                masks=[changed_masks(f,z['empty'],keep,locations(h,keep,'centroid',cut)) for f,h in zip(flat,heat)]
                order=np.arange(len(masks)).reshape(-1,5)[:,::-1].ravel()
                for d,(view,ms) in enumerate(((z,masks),(reverse,[masks[i] for i in order]))):
                    for w,(k,pair,x,initial,y,_,mask) in enumerate(pairs_from_masks(view,ms,return_masks=True)):
                        tr=ref[q,g,t,d,w]
                        good=(tr>=0).all() and (ref[:,:,:,:,w]==tr).all() and len(set(tr))==len(view['departures'][w])
                        caps=view['cap_masks'][w];ys,xs=np.array([center(m) for m in caps]).T;area=caps.sum((1,2));ov=(mask[:,None]&caps).sum((2,3))
                        anchor=np.where(mask[:,ys,xs],np.arange(k)[:,None],-1).max(0,initial=-1)
                        raw,av=raw_track(view,w,pair,x,initial,mask);prob=np.zeros(av.shape)
                        if av.any():prob[av]=np.clip(scores(read,raw[av],'full'),1/(1+np.exp(12)),1/(1+np.exp(-12)))
                        app=prob.sum(1)/av.sum(1)<.5
                        x=np.asarray(x,np.float32).reshape(-1,9,4,3);pair=np.asarray(pair,int).reshape(-1,2)
                        v,valid=spread(x);rad=valid&(v>radii[f'{s}_0']['threshold'])
                        pred=batch_scores(mot,x)>=.5 if len(x) else np.zeros(0,bool)
                        for m,veto in enumerate((np.zeros(len(x),bool),rad,pred,y==1)):
                            join=y==0 if m==3 else app&~veto
                            count=components(k,pair[join])[0]
                            right=good and label_graph(k,pair,join,anchor,ov,area,tr)
                            rows.append([ident,c,rank,n,q,g,t,s,d,w,m,count,len(set(tr)) if good else -1,int(right),
                                (y==1).sum(),(y==0).sum(),(veto&(y==0)).sum(),(~veto&(y==1)).sum()])
        print(c,fold,rank,ident,flush=True)
    np.savez_compressed(root/f'{c}-{fold}.npz',rows=rows)
    (root/f'audit-{c}-{fold}.json').write_text(json.dumps(rejected))


def score(root):
    a=np.concatenate([np.load(root/f'{c}-{f}.npz')['rows'] for c,f in np.ndindex(4,2)])
    ids=np.unique(a[:,0]);assert len(ids)==64
    boot=np.random.default_rng(499).integers(64,size=(10000,64))
    layouts={};stat={};gates={};dif={}
    for s,q,g,t,m in np.ndindex(2,2,2,2,4):
        b=a[(a[:,7]==s)&(a[:,4]==q)&(a[:,5]==g)&(a[:,6]==t)&(a[:,10]==m)]
        obs=[]
        for i in ids:
            z=b[b[:,0]==i];assert len(z)==2*2**(z[0,3]-1)
            counts=z[:,11]==z[:,12];joint=counts&(z[:,13]==1)
            obs.append([joint.all(),joint[z[:,8]==0].all(),joint[z[:,8]==1].all(),joint.mean(),counts.mean(),(z[:,12]>=0).all()])
        key=f'{s}_{q}_{g}_{t}_{m}';mat=np.array(obs)
        stat[key]={k:bounds(col,boot) for k,col in zip(('joint','forward','reverse','world_joint','world_count','verified'),mat.T)}
        stat[key].update(missed=int(b[:,17].sum()),separate=int(b[:,14].sum()),false_veto=int(b[:,16].sum()),together=int(b[:,15].sum()))
        layouts[key]=mat[:,0]
    for s in (0,1):
        for q in (0,1):
            for name,idx,other in [('turn',(0,0),(0,1)),('strength',(1,1),(0,1))]:
                def col(v):return layouts[f'{s}_{q}_{v[0]}_{v[1]}_1'].astype(float)
                dif[f'{s}_{q}_{name}']=bounds(col(idx)-col(other),boot)
        v=dif[f'{s}_1_turn'];u=dif[f'{s}_1_strength']
        gates[s]=dict(rotation=bool(v[0]>=.10 and v[1]>0 and dif[f'{s}_0_turn'][0]>=-.05),strength=bool(u[0]>=.10 and u[1]>0))
    (root/'final.json').write_text(json.dumps(dict(systems=stat,effects=dif,gates=gates),indent=2)+'\n')
    np.savez_compressed(root/'layouts.npz',ids=ids,**layouts)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--fold',type=int,choices=(0,1))
    a=p.parse_args()
    if a.cell is None:score(a.root)
    else:collect(a.root,a.cell,a.fold)
