"""Test ordinary physical group counts on matched four- and five-cap straight chains."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from dense_motion.cap_support_probe import changed_masks,locations
from dense_motion.connector_coat_data import label_graph,painted_owners
from dense_motion.direct_connection_held import raw_track,components
from dense_motion.appearance_lesson_fit import model as appearance
from dense_motion.connector_coat_score import scores,bounds
from dense_motion.repaint_center_data import center,settings,coatings
from dense_motion.visible_connector_pilot import model,build_chain,pairs_from_masks,window,Reject


def chain(ident,c,rank,n,paint,coat,edit=False):
    return build_chain(ident,c,rank,(.85,1.15)[(rank//2+c)%2],False,n,paired_five=True,nudge=False,cap_evidence=True,
                       track_evidence=True,end_departures=True,paint_override=paint,link_paint=coat,require_cap_visibility=not edit)


@torch.inference_mode()
def collect(root,c,fold):
    home=root.parent;cuts=json.loads((home/'center-readout-481/thresholds.json').read_text());nets=[]
    for s in (0,1):
        read=appearance().eval();read.load_state_dict(torch.load(home/'direct-connection-489/results'/f'{s}-colift-8000.pt',weights_only=True,map_location='cpu'))
        mark=model().eval();mark.load_state_dict(torch.load(home/'repaint-centers/results'/f'{s}-varied-2000.pt',weights_only=True,map_location='cpu'))
        nets.append((mark,cuts[str(s)]['centroid']['threshold'],read))
    rows=[];bad=Counter()
    for rank in range(fold,16,2):
        color=settings(c+101,rank,5,True);colors={5:color,4:color[rank%2:rank%2+4]}
        for attempt in range(1000):
            ident=493000000+c*200000+rank*1000+attempt;coats=coatings(ident,c,rank,True)
            try:
                films={(q,n):chain(ident,c,rank,n,colors[n],coat) for q,coat in enumerate(coats) for n in (4,5)}
                break
            except Reject as exc:bad[str(exc)]+=1
        else:raise RuntimeError((c,rank,bad))
        for n in (4,5):
            own=np.array([painted_owners(films[q,n],ident,c,rank,colors[n],coat,chain) for q,coat in enumerate(coats)])
            for q in (0,1):
                z=films[q,n];frames=z['movies'].reshape(-1,128,128,3);keep=window(z)
                reverse=dict(z,movies=z['movies'][:,::-1].copy(),departures=z['end_departures'],cap_masks=z['track_masks'][:,-1])
                for s,(mark,cut,read) in enumerate(nets):
                    heat=mark(torch.from_numpy(frames))[:,0].sigmoid().numpy()
                    ms=[changed_masks(f,z['empty'],keep,locations(h,keep,'centroid',cut)) for f,h in zip(frames,heat)]
                    ix=np.arange(len(ms)).reshape(-1,5)[:,::-1].ravel()
                    for d,(view,seq) in enumerate(((z,ms),(reverse,[ms[i] for i in ix]))):
                        for w,(k,pairs,x,initial,y,_,masks) in enumerate(pairs_from_masks(view,seq,return_masks=True)):
                            tr=own[q,d,w];valid=(tr>=0).all() and (own[:,:,w]==tr).all() and len(set(tr))==len(view['departures'][w])
                            cap=view['cap_masks'][w];ys,xs=np.array([center(m) for m in cap]).T
                            anchor=np.max(np.where(masks[:,ys,xs],np.arange(k)[:,None],-1),axis=0,initial=-1)
                            raw,av=raw_track(view,w,pairs,x,initial,masks);prob=np.zeros(av.shape)
                            if av.any():prob[av]=np.clip(scores(read,raw[av],'full'),1/(1+np.exp(12)),1/(1+np.exp(-12)))
                            pooled=prob.sum(1)/av.sum(1)<.5
                            pairs=np.asarray(pairs,int).reshape(-1,2);physical=len(set(tr)) if valid else -1
                            record=[ident,c,rank,n,q,s,d,w,k,physical]
                            for join in (pooled,y==0):
                                hits=valid and label_graph(k,pairs,join,anchor,(masks[:,None]&cap).sum((2,3)),cap.sum((1,2)),tr)
                                record.extend([components(k,pairs[join])[0],hits])
                            rows.append(record)
        print(c,fold,rank,ident,flush=True)
    np.savez_compressed(root/f'{c}-{fold}.npz',rows=rows)
    (root/f'audit-{c}-{fold}.json').write_text(json.dumps(bad))


def score(root):
    rows=np.concatenate([np.load(root/f'{c}-{f}.npz')['rows'] for c,f in np.ndindex(4,2)])
    ids=np.unique(rows[:,0]);assert len(ids)==64
    bootstrap=np.random.default_rng(493491).integers(64,size=(10000,64));bank={};stats={};gates={}
    for s,q in np.ndindex(2,2):
        for n in (4,5):
            v=rows[(rows[:,3]==n)&(rows[:,4]==q)&(rows[:,5]==s)];worlds=1<<(n-1)
            for name,col in [('model',10),('removal',12)]:
                obs=[]
                for ident in ids:
                    b=v[v[:,0]==ident];b=b[np.lexsort((b[:,7],b[:,6]))]
                    assert np.array_equal(b[:,7],np.tile(np.arange(worlds),2))
                    count=(b[:,col]==b[:,9]).reshape(2,-1);groups=b[:,col+1].astype(bool).reshape(2,-1);joint=count&groups
                    # A prefix removal changes the first, most significant, edge. A suffix removal changes the last.
                    extra_bit=(n-2 if int(b[0,2])%2 else 0)
                    subset=(np.arange(worlds)&(1<<extra_bit))==0 if n==5 else np.ones(worlds,bool)
                    pairs=[(w,w|1<<k) for w in range(worlds) for k in range(n-1) if not w&(1<<k)]
                    i,j=np.array(pairs).T
                    obs.append([joint.all(),count.all(),groups.all(),count[:,-1].all(),(count[:,i]&count[:,j]).mean(),joint[:,subset].all(),(b[:,9]>=0).all()])
                for j,k in enumerate(('joint','count','groups','fully_released','both_release_counts','matched_worlds','verified')):
                    key=f'{s}_{q}_{n}_{name}_{k}';a=np.array(obs)[:,j];bank[key]=a;stats[key]=bounds(a,bootstrap)
        gain=bank[f'{s}_{q}_5_model_joint']-bank[f'{s}_{q}_4_model_joint']
        stats[f'{s}_{q}_length_effect']=bounds(gain,bootstrap)
        gates[f'{s}_{q}']=bool(stats[f'{s}_{q}_5_model_joint'][0]>=.75 and gain.mean()>=-.1 and stats[f'{s}_{q}_5_model_both_release_counts'][0]>=.85)
    np.savez_compressed(root/'layouts.npz',ids=ids,**bank)
    (root/'final.json').write_text(json.dumps(dict(systems=stats,gates=gates),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--fold',type=int,choices=(0,1));a=p.parse_args()
    if a.cell is None:score(a.root)
    else:collect(a.root,a.cell,a.fold)
