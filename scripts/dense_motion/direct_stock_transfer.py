"""Replay archived hidden-stock visits with the newer ordinary cap proposals and physical grouping reads."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.cap_support_probe import changed_masks, locations
from dense_motion.covered_assemblies import excursions,candidates,patches,batch_scores
from dense_motion.covered_memory_score import score as memory_score
from dense_motion.assembly_score import components
from dense_motion.connector_coat_score import system,scores
from dense_motion.direct_connection_held import raw_track
from dense_motion.temporal_connection_transfer import PAINTS,networks
from dense_motion.visible_connector_pilot import model,window
from dense_motion.appearance_lesson_fit import model as appearance_model


@torch.inference_mode()
def prepare(root,c):
    src=root.parent/'direction-balanced-stocks'/'memory'/f'cell-{c}'
    ids=json.loads((src/'manifest.json').read_text())['ids']
    cuts=json.loads((root.parent/'center-readout-481/thresholds.json').read_text())
    nets=[]
    for s in (0,1):
        _,mot,_=networks(root.parent/'mixed-paint-lesson',s,False)
        mark=model().eval()
        mark.load_state_dict(torch.load(root.parent/'repaint-centers/results'/f'{s}-varied-2000.pt',weights_only=True,map_location='cpu'))
        nets.append((mark,cuts[str(s)]['centroid']['threshold'],mot))
    for ident in ids:
        bank={}
        with np.load(src/f'{ident}.npz') as film:
            closed,empty=film['closed'],film['empty']
            keep=window(dict(box=film['box'],hopper=film['hopper']))
            for q,color in enumerate(PAINTS):
                movies=film[color].reshape(8,5,128,128,3)
                seq=[closed]
                for movie in movies:
                    seq.extend(movie[[0,1,2,3,4,3,2,1,0]]);seq.append(closed)
                runs=excursions(np.stack(seq),closed)
                assert len(runs)==8 and all(len(v)==9 for v,_ in runs)
                for v,(clip,xy) in enumerate(runs):
                    bank[f'xy_{q}_{v}']=xy
                    frames=clip[:5];obs=torch.from_numpy(frames)
                    for s,(mark,cut,mot) in enumerate(nets):
                        masks=[changed_masks(f,empty,keep,locations(h,keep,'centroid',cut)) for f,h in zip(frames,mark(obs)[:,0].sigmoid().numpy())]
                        for d in (0,1):
                            order=np.arange(5) if d==0 else np.arange(4,-1,-1)
                            ms=[masks[i] for i in order];pics=frames[order]
                            points=np.full((5,max(map(len,ms)),2),np.nan)
                            for t,m in enumerate(ms):
                                points[t,:len(m)]=np.array([np.argwhere(u).mean(0) for u in m]).reshape(-1,2)
                            n,pairs,x=candidates(points,16)
                            initial=patches(points[0],pairs,pics[0],empty)
                            rgb,av=raw_track(dict(movies=pics[None],empty=empty),0,pairs,x,initial,ms[0])
                            motion=batch_scores(mot,np.array(x)) if pairs else []
                            meta=dict(k=n,pair=np.asarray(pairs,int).reshape(-1,2),rgb=rgb,avail=av,motion=motion)
                            bank.update({f'{s}_{q}_{d}_{v}_{k}':val for k,val in meta.items()})
        np.savez_compressed(root/f'{ident}.npz',**bank)
        print(c,ident,flush=True)


def read(root,c,trained):
    src=root.parent/'direction-balanced-stocks'/'memory'/f'cell-{c}'
    ids=json.loads((src/'manifest.json').read_text())['ids'];nets=[]
    for s in (0,1):
        by={}
        if trained:
            for a in ('colift','direct'):
                net=appearance_model().eval();net.load_state_dict(torch.load(root.parent/'direct-connection-489/results'/f'{s}-{a}-8000.pt',map_location='cpu',weights_only=True));by[a]=net
        else:by['start']=system(root,s,'varied')
        nets.append(by)
    out={}
    for ident in ids:
        with np.load(root/f'{ident}.npz') as z:
            for q,color in enumerate(PAINTS):
                xy=np.stack([z[f'xy_{q}_{v}'] for v in range(8)])
                for d in (0,1):
                    counts={};native=[]
                    for s,by in enumerate(nets):
                        rows=[{k:z[f'{s}_{q}_{d}_{v}_{k}'] for k in ('k','pair','rgb','avail','motion')} for v in range(8)]
                        av=np.concatenate([r['avail'] for r in rows]);raw=np.concatenate([r['rgb'] for r in rows]);m=np.concatenate([r['motion'] for r in rows])<.5
                        votes={} if trained else {'motion':m}
                        for a,net in by.items():
                            prob=np.zeros(av.shape)
                            if av.any():prob[av]=np.clip(scores(net,raw[av],'full'),1/(1+np.exp(12)),1/(1+np.exp(-12)))
                            v=prob.sum(1)/av.sum(1)<.5;votes[a]=v;votes[a+'_veto']=v&m
                        native.append([int(r['k']) for r in rows])
                        for a,v in votes.items():
                            offset=0;ns=[]
                            for r in rows:
                                end=offset+len(r['pair']);ns.append(components(int(r['k']),r['pair'][v[offset:end]])[0]);offset=end
                            counts.setdefault(a,[]).append(ns)
                    for a,val in counts.items():
                        out.setdefault((color,d,a),[]).append((val,[xy,xy],native))
    for (color,d,a),data in out.items():
        dest=root/f'{color}-{d}-{a}';dest.mkdir(exist_ok=True)
        np.savez_compressed(dest/f'cell-{c}.npz',ids=ids,counts=[r[0] for r in data],locations=[r[1] for r in data],native=[r[2] for r in data])


def summarize(root,trained):
    out={}
    for color in PAINTS:
        for d in (0,1):
            for arm in (('colift','direct','colift_veto','direct_veto') if trained else ('start','start_veto','motion')):
                dest=root/f'{color}-{d}-{arm}';memory_score(dest,470,root.parent)
                z=json.loads((dest/'summary.json').read_text());result={}
                for s in (0,1):
                    v=[z['evidence'][f'{q}_{s}'] for q in (0,1)]
                    result[s]=dict(passed=sum(z['gates'][f'{q}_{s}_{k}'] for q in (0,1) for k in (1,2,3)),
                                   all_visits=np.mean([j['all_visits_correct'][0] for j in v]),visit_accuracy=np.mean([j['visit_correct'][0] for j in v]))
                out[f'{color}_{d}_{arm}']=result
    tag='final' if trained else 'baseline'
    (root/f'{tag}.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--prepare',action='store_true');p.add_argument('--trained',action='store_true');a=p.parse_args()
    if a.prepare:prepare(a.root,a.cell)
    elif a.cell is not None:read(a.root,a.cell,a.trained)
    else:summarize(a.root,a.trained)
