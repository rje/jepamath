"""Restrict candidates to the observed opening and align the two motion reads of a cap pair."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import binary_dilation
from dense_motion.direct_stock_transfer import PAINTS,excursions,model,networks,window,locations,changed_masks,candidates,patches,raw_track,batch_scores,scores,components,memory_score,appearance_model
from dense_motion.two_groups_score import tracks
from dense_motion.mixed_paint_lesson_data import held_memory


def observe(frames,empty,seq,mot,net):
    points=np.full((5,max(map(len,seq)),2),np.nan)
    for t,m in enumerate(seq):
        points[t,:len(m)]=np.array([np.argwhere(v).mean(0) for v in m]).reshape(-1,2)
    n,pairs,x=candidates(points,16)
    pos,valid=tracks(points)
    p0=patches(points[0],pairs,frames[0],empty)
    rgb,av=raw_track(dict(movies=frames[None],empty=empty),0,pairs,x,p0,seq[0])
    prob=np.zeros(av.shape)
    if av.any():prob[av]=np.clip(scores(net,rgb[av],'full'),1/(1+np.exp(12)),1/(1+np.exp(-12)))
    join=prob.sum(1)/av.sum(1)<.5
    motion=batch_scores(mot,np.asarray(x)) if pairs else np.empty(0)
    return dict(n=n,pairs=np.asarray(pairs,int).reshape(-1,2),path=pos[:5],valid=valid[:5].all(0),appearance=join,motion=motion,features=np.asarray(x,np.float32).reshape(-1,9,4,3))


def compare(cur,other,orient=False):
    start=other['path'][0];end=cur['path'][-1];mapping={}
    for i in np.flatnonzero(cur['valid']):
        hit=np.flatnonzero(other['valid']&(start==end[i]).all(1)&(other['path'][-1]==cur['path'][0,i]).all(1))
        if len(hit)==1:mapping[i]=int(hit[0])
    by={tuple(pair):p for pair,p in zip(other['pairs'],other['motion'])}
    stronger=cur['motion'].copy();matched=0
    for j,(a,b) in enumerate(cur['pairs']):
        if a not in mapping or b not in mapping:continue
        key=tuple(sorted((mapping[a],mapping[b])))
        if key in by:
            if orient:
                first=np.linalg.norm(cur['path'][0,a]-cur['path'][0,b])
                last=np.linalg.norm(cur['path'][-1,a]-cur['path'][-1,b])
                if last<first:stronger[j]=by[key]
                elif last==first:stronger[j]=(stronger[j]+by[key])*.5
            else:stronger[j]=max(stronger[j],by[key])
            matched+=1
    def count(m):return components(cur['n'],cur['pairs'][cur['appearance']&(m<.5)])[0]
    flips=((cur['motion']<.5)!=(stronger<.5))&cur['appearance']
    return count(cur['motion']),count(stronger),matched,int(flips.sum())


@torch.inference_mode()
def collect(root,c,panel,orient=False):
    bank=root.parent/'direction-balanced-stocks' if panel==470 else root
    src=bank/'memory'/f'cell-{c}';ids=json.loads((src/'manifest.json').read_text())['ids']
    cuts=json.loads((root.parent/'center-readout-481/thresholds.json').read_text());nets=[]
    for s in (0,1):
        mot=networks(root.parent/'mixed-paint-lesson',s,False)[1]
        mark=model().eval();mark.load_state_dict(torch.load(root.parent/'repaint-centers/results'/f'{s}-varied-2000.pt',map_location='cpu',weights_only=True))
        app=appearance_model().eval();app.load_state_dict(torch.load(root.parent/'direct-connection-489/results'/f'{s}-colift-8000.pt',map_location='cpu',weights_only=True))
        nets.append((mark,cuts[str(s)]['centroid']['threshold'],mot,app))
    rows=[];positions=[]
    for ident in ids:
        with np.load(src/f'{ident}.npz') as f:
            keep=window(dict(box=f['box'],hopper=f['hopper']));closed,empty=f['closed'],f['empty']
            for q,color in enumerate(PAINTS):
                movies=f[color].reshape(8,5,128,128,3);seq=[closed]
                for movie in movies:seq.extend(movie[[0,1,2,3,4,3,2,1,0]]);seq.append(closed)
                runs=excursions(np.stack(seq),closed);assert len(runs)==8
                for v,(clip,xy) in enumerate(runs):
                    positions.append([ident,q,v,*xy]);frames=clip[:5]
                    active=(abs(frames.astype(np.int16)-closed).max(-1)>10).any(0)
                    zone=keep&binary_dilation(active,structure=np.ones((3,3),bool),iterations=2)
                    for s,(mark,cut,mot,net) in enumerate(nets):
                        heat=mark(torch.from_numpy(frames))[:,0].sigmoid().numpy()
                        marks=[locations(h,keep,'centroid',cut) for h in heat]
                        original=[changed_masks(im,empty,keep,m) for im,m in zip(frames,marks)]
                        for arm,area in enumerate((keep,zone)):
                            if orient and arm==0:continue
                            masks=original if arm==0 else [changed_masks(im,empty,area,m) for im,m in zip(frames,marks)]
                            both=[observe(frames,empty,masks,mot,net),observe(frames[::-1],empty,masks[::-1],mot,net)]
                            for d,cur in enumerate(both):
                                first,two,matched,changed=compare(cur,both[1-d],orient)
                                low=components(cur['n'],cur['pairs'])[0]
                                rows.append([ident,s,q,d,arm,v,cur['n'],low,len(cur['pairs']),matched,first,two,changed])
        print(c,ident,flush=True)
    np.savez_compressed(root/f'{c}.npz',rows=rows,positions=positions)
    rows=np.array(rows);positions=np.array(positions)
    if panel==470 and not orient:
        for q,color in enumerate(PAINTS):
            for d in (0,1):
                old=np.load(root.parent/'direct-stock-transfer'/f'{color}-{d}-colift_veto'/f'cell-{c}.npz')
                for s in (0,1):
                    take=rows[(rows[:,1]==s)&(rows[:,2]==q)&(rows[:,3]==d)&(rows[:,4]==0)]
                    np.testing.assert_array_equal(take[:,10].reshape(16,8),old['counts'][:,s])
    for q,color in enumerate(PAINTS):
        for d,area,vote in np.ndindex(2,2,2):
            if orient and area==0:continue
            dest=root/f'{color}-{d}-{area}-{vote}';dest.mkdir(exist_ok=True)
            a=rows[(rows[:,2]==q)&(rows[:,3]==d)&(rows[:,4]==area)]
            counts=np.stack([a[a[:,1]==s,10+vote].reshape(-1,8) for s in (0,1)],axis=1)
            loc=positions[positions[:,1]==q,3:].reshape(-1,8,2)
            np.savez_compressed(dest/f'cell-{c}.npz',ids=ids,counts=counts,locations=np.repeat(loc[:,None],2,axis=1))


def score(root,panel,orient=False):
    rows=np.concatenate([np.load(root/f'{c}.npz')['rows'] for c in range(4)]);stats={};arrays={}
    for q,color in enumerate(PAINTS):
        for d,area,vote in np.ndindex(2,2,2):
            if orient and area==0:continue
            dest=root/f'{color}-{d}-{area}-{vote}';memory_score(dest,panel,root.parent)
            mem=json.loads((dest/'summary.json').read_text())
            for s in (0,1):
                a=rows[(rows[:,1]==s)&(rows[:,2]==q)&(rows[:,3]==d)&(rows[:,4]==area)]
                assert np.array_equal(a[:,5],np.tile(np.arange(8),64))
                truth=np.tile([1,2,2,3],128)
                possible=((truth>=a[:,7])&(truth<=a[:,6])).reshape(64,8).all(1)
                good=(a[:,10+vote]==truth).reshape(64,8).all(1)
                key=f'{s}_{q}_{d}_{area}_{vote}'
                stats[key]=dict(feasible=int(possible.sum()),all_visits=int(good.sum()),visit=float((a[:,10+vote]==truth).mean()),
                                gates=sum(mem['gates'][f'{j}_{s}_{k}'] for j in (0,1) for k in (1,2,3)),
                                aligned=int(a[:,9].sum()),pairs=int(a[:,8].sum()),changed=int(a[:,12].sum()) if a.shape[1]>12 else None)
                arrays[key]=good.astype(float);arrays[key+'_feasible']=possible.astype(float)
    gates={};effects={}
    for s in (0,1):
        def delta(paints,dirs,better,ref,metric):
            vals=[arrays[f'{s}_{q}_{d}_{better}'+metric]-arrays[f'{s}_{q}_{d}_{ref}'+metric] for q in paints for d in dirs]
            a=np.mean(vals,axis=0);boot=np.random.default_rng(panel+10+s).integers(64,size=(10000,64))
            return [float(a.mean()),*np.quantile(a[boot].mean(1),[.025,.975]).tolist()]
        if orient:
            rev=delta((1,2,3),(1,),'1_1','1_0','');fwd=delta((1,2,3),(0,),'1_1','1_0','');fam=delta((0,),(0,),'1_1','1_0','')
            effects[s]=dict(reverse=rev,forward=fwd,familiar_forward=fam)
            gates[s]=dict(oriented=bool(rev[0]>=.10 and min(fwd[0],fam[0])>=-.05 and (panel==470 or rev[1]>0)))
            if panel==470:
                prev=json.loads((root.parent/'stock-direction-470/final.json').read_text())['systems']
                for q,d in np.ndindex(4,2):
                    key=f'{s}_{q}_{d}_1_0'
                    for met in ('gates','all_visits','pairs'):assert stats[key][met]==prev[key][met]
            continue
        a=delta((1,2,3),(0,1),'1_0','0_0','_feasible');af=delta((0,),(0,1),'1_0','0_0','_feasible')
        rev=delta((1,2,3),(1,),'0_1','0_0','');fwd=delta((1,2,3),(0,),'0_1','0_0','');fam=delta((0,),(0,),'0_1','0_0','')
        effects[s]=dict(opening=a,opening_familiar=af,reverse=rev,forward=fwd,familiar_forward=fam)
        gates[s]=dict(opening=bool(a[0]>=.05 and af[0]>=-.05),both_directions=bool(rev[0]>=.1 and min(fwd[0],fam[0])>=-.05))
    (root/'final.json').write_text(json.dumps(dict(systems=stats,gates=gates,effects=effects),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--panel',type=int,choices=(470,492,494),default=470);p.add_argument('--cell',type=int);p.add_argument('--render',action='store_true');p.add_argument('--orientation',action='store_true');a=p.parse_args()
    if a.render:held_memory(a.root,a.cell,panel=a.panel)
    elif a.cell is not None:collect(a.root,a.cell,a.panel,a.orientation)
    else:score(a.root,a.panel,a.orientation)
