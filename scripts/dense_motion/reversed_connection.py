"""Trace exactly reversed native films, marking and lifting the same cap at either physical endpoint."""
from pathlib import Path
from itertools import product
from collections import Counter
import json
import argparse
import numpy as np
import torch
from dense_motion.temporal_connection_held import HELD,REGIMES,build_chain,queries,Reject,networks,freeze_scene
from dense_motion.temporal_connection_score import decisions,read,physical_queries,world_counts,TRUTH,draws,describe


@torch.inference_mode()
def collect(root,c,panel=467):
    folder=root/'bank';folder.mkdir(exist_ok=True,parents=True)
    nets=[networks(root.parent/'mixed-paint-lesson',s,False) for s in (0,1)]
    fields=('ids','rows','motion','features','available','y','pair','anchors','owner','cap_area','event_area','region_area','cap_overlap','event_overlap')
    if panel==479:fields+=('geometry',)
    banks=[{k:[] for k in fields} for _ in nets];ids=[];bad=Counter();palette=np.c_[HELD[[0,2]],np.ones(2)]
    for rank in range(16):
        scale=(.85,1.15)[rank%2];strength=(.48,1.)[(rank//2+c)%2]
        ix=np.ones(4,int);ix[1]=0;ix[(0,2,3)[(rank+c)%3]]=0;coat=palette[ix if (rank+c)%2==0 else 1-ix]
        for at in range(1000):
            ident=panel*1000000+c*200000+rank*1000+at
            try:
                clips={}
                timing_panel=panel==473
                geometry_panel=panel==475
                for q,p in enumerate((coat,coat) if timing_panel or geometry_panel else (None,coat)):
                    for g,(touch,nudge) in enumerate(REGIMES[:3]):
                        z=build_chain(ident,c,rank,scale,touch,4,nudge=nudge,nudge_scale=strength,graph='bend' if geometry_panel and not q else 'branch',paint_override=p,cap_evidence=True,track_evidence=True,end_departures=True,steady_phase=bool(timing_panel and q))
                        rev=dict(z,movies=z['movies'][:,::-1].copy(),cap_masks=z['track_masks'][:,-1],departures=z['end_departures'])
                        for d,scene in enumerate((z,rev)):
                            truth=[queries(scene,w) for w in range(8)];clips[q,3*d+g]=(scene,truth)
                        np.testing.assert_array_equal([v[1] for v in clips[q,g][1]],[v[1] for v in clips[q,3+g][1]])
                        if q and not geometry_panel:np.testing.assert_array_equal([v[1] for v in clips[0,g][1]],[v[1] for v in clips[1,g][1]])
                        if q and geometry_panel:
                            np.testing.assert_array_equal([len(set(v[1])) for v in clips[0,g][1]],[len(set(v[1])) for v in clips[1,g][1]])
                        if timing_panel and q:
                            ref=clips[0,g][0]
                            np.testing.assert_array_equal(ref['movies'][:,[0,4]],z['movies'][:,[0,4]])
                            np.testing.assert_array_equal(ref['track_masks'][:,[0,4]],z['track_masks'][:,[0,4]])
                            assert np.any(ref['movies'][:,1:4]!=z['movies'][:,1:4])
                            for old,new in zip(ref['departures']+ref['end_departures'],z['departures']+z['end_departures'],strict=True):
                                np.testing.assert_array_equal(old,new)
                        np.testing.assert_array_equal(rev['movies'][:,::-1],z['movies'])
                break
            except Reject as err:bad[str(err)]+=1
        else:raise RuntimeError((c,rank,bad))
        ids.append(ident)
        for b in banks:b['ids'].append(ident)
        for (q,g),(z,truth) in clips.items():
            if c==rank==0 and q==1:
                owners=truth[5][1];np.savez_compressed(folder/f'example-{g}.npz',movies=z['movies'][5],empty=z['empty'],lifted=z['departures'][5][owners[1]],cap=z['cap_masks'][5,1],owner=owners)
            for s,(det,mot,apps) in enumerate(nets):
                b=banks[s]
                for w,record in enumerate(freeze_scene(z,det,mot,apps['start'],include_trajectory=panel==479)):
                    n,pairs,m,y,known,ms,avail,feat=record[:8]
                    if panel==479:b['geometry'].extend(record[8])
                    coords,owner,events=truth[w];caps=z['cap_masks'][w];anchors=np.max(np.where(ms[:,coords[:,0],coords[:,1]],np.arange(n)[:,None],-1),axis=0,initial=-1)
                    b['rows'].append([ident,q,g,w,n,len(pairs),known]);b['pair'].extend(pairs);b['motion'].extend(m);b['y'].extend(y)
                    if pairs:b['available'].extend(avail);b['features'].extend(feat)
                    for k,v in [('anchors',anchors),('owner',owner),('cap_area',caps.sum((1,2))),('event_area',events.sum((1,2)))]:b[k].append(v)
                    for k,v in [('region_area',ms.sum((1,2))),('cap_overlap',(ms[:,None]&caps).sum((2,3))),('event_overlap',(ms[:,None]&events).sum((2,3)))]:b[k].extend(v)
        print(c,rank,ident,sum(bad.values()),flush=True)
    for s,b in enumerate(banks):np.savez_compressed(folder/f'{c}-{s}.npz',**b)
    (folder/f'audit-{c}.json').write_text(json.dumps(dict(ids=ids,rejected=bad))+'\n')


def summarize(root):
    rd=draws(4,16,467817);archive={};stats={};effects={};gates={}
    for s in (0,1):
        b=read(root/'bank',s);ids=b['ids'];assert len(set(ids))==64 and (ids//1000000==467).all()
        np.testing.assert_array_equal(archive.setdefault('ids',ids),ids)
        for a,v in decisions(root.parent/'temporal-connection',b,s,True).items():
            hits,iou=physical_queries(b,v,settings=6)
            pred=world_counts(b,v,{(q,g):8 for q,g in product((0,1),range(6))})
            for q,g in product((0,1),range(6)):
                k=f'{s}_{q}_{g}_{a}';h=hits[:,q,g];correct=archive[k]=h.all((1,2))
                stats[k]=dict(complete=describe(correct,rd),direct=describe(h.mean((1,2)),rd),counts=describe((pred[q,g]==TRUTH).mean(1),rd),iou=describe(iou[:,q,g].mean((1,2)),rd))
                if g>=3:effects[k]=describe(correct.astype(float)-archive[f'{s}_{q}_{g-3}_{a}'],rd)
            means=[]
            for d in (0,1):
                mean=np.mean([archive[f'{s}_{q}_{3*d+g}_{a}'] for q,g in product((0,1),range(3))],0)
                means.append(mean);stats[f'{s}_{d}_{a}_mean']=describe(mean,rd)
            v=effects[f'{s}_{a}_mean']=describe(means[1]-means[0],rd);gates[f'{s}_{a}']=bool(v[0]>=-.05)
    (root/'final.json').write_text(json.dumps(dict(systems=stats,effects=effects,gates=gates),indent=2)+'\n')
    np.savez_compressed(root/'layouts.npz',**archive)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--panel',type=int,choices=(467,469,473,475,479),default=467);a=p.parse_args()
    if a.cell is None:summarize(a.root)
    else:collect(a.root,a.cell,a.panel)
