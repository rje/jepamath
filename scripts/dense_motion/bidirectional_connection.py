"""Pool opposite playback logits for candidate edges matched by native optical tracks alone."""
import argparse
from pathlib import Path
from itertools import product
import json
import numpy as np
import torch
from dense_motion.reversed_connection import build_chain,REGIMES,HELD,networks,read,physical_queries,draws,describe
from dense_motion.four_cap_transfer import partition,window
from dense_motion.two_groups_score import tracks
from dense_motion.temporal_connection_fit import reader,tensors,arm_input


def endpoint_map(paths,seen,reverse,rev_seen):
    first,other=paths[0],reverse[0]
    mapped={}
    for i,pt in enumerate(paths[4]):
        if not seen[4,i]:continue
        matches=np.flatnonzero(np.linalg.norm(other-pt,axis=1)<1e-6)
        if len(matches)!=1:continue
        j=int(matches[0])
        if rev_seen[4,j] and np.linalg.norm(reverse[4,j]-first[i])<1e-6:mapped[i]=j
    assert len(set(mapped.values()))==len(mapped)
    return mapped


@torch.inference_mode()
def match_cell(root,c,study_name='reversed-connection',measure_rigidity=False):
    study=root.parent/study_name;folder=study/'bank';ids=json.loads((folder/f'audit-{c}.json').read_text())['ids']
    palette=np.c_[HELD[[0,2]],np.ones(2)]
    nets=[networks(root.parent/'mixed-paint-lesson',s,False)[0] for s in (0,1)]
    banks=[np.load(folder/f'{c}-{s}.npz') for s in (0,1)];indices=[];matched=[[] for _ in nets]
    spans=[np.full(len(b['y']),np.nan) for b in banks] if measure_rigidity else None
    for b in banks:
        lut={};off=rr=0
        for j,(ident,q,g,w,n,k,_) in enumerate(b['rows']):
            lut[ident,q,g,w]=(slice(off,off+k),slice(rr,rr+n),j);off+=k;rr+=n
        indices.append(lut)
    for rank,ident in enumerate(ids):
        ix=np.ones(4,int);ix[1]=0;ix[(0,2,3)[(rank+c)%3]]=0
        coat=palette[ix if (rank+c)%2==0 else 1-ix]
        for q,paint in enumerate((None,coat)):
            for g,(touch,nudge) in enumerate(REGIMES[:3]):
                z=build_chain(ident,c,rank,(.85,1.15)[rank%2],touch,4,graph='branch',nudge=nudge,
                              nudge_scale=(.48,1.)[(rank//2+c)%2],paint_override=paint)
                frames=z['movies'].reshape(-1,128,128,3);delta=abs(frames.astype(np.int16)-z['empty']).max(-1)>10
                for s,det in enumerate(nets):
                    b=banks[s];centers=[]
                    for logits,d in zip(det(torch.from_numpy(frames)).numpy(),delta,strict=True):
                        masks=partition(logits,window(z))[0];masks=masks[(masks&d).sum((1,2))>=.5*masks.sum((1,2))]
                        centers.append(np.array([np.argwhere(m).mean(0) for m in masks]).reshape(-1,2))
                    for w in range(8):
                        pts=centers[5*w:5*w+5];loc=np.full((5,max(map(len,pts)),2),np.nan)
                        for k,arr in enumerate(pts):loc[k,:len(arr)]=arr
                        path,seen=tracks(loc);rev,revseen=tracks(loc[::-1]);mapping=endpoint_map(path,seen,rev,revseen)
                        slices=[];owners=[]
                        for d in (0,1):
                            sl,rr,j=indices[s][ident,q,g+3*d,w];slices.append(sl)
                            assert rr.stop-rr.start==len(pts[4*d])
                            if measure_rigidity:
                                from dense_motion.crowded_binding_data import pair_features
                                from dense_motion.rigid_distance import variation
                                steps,known=(rev,revseen) if d else (path,seen)
                                spans[s][sl]=variation(pair_features(steps,known,b['pair'][sl]))
                            overlap=b['cap_overlap'][rr]
                            assigned=(overlap>=.5*b['region_area'][rr,None])&(overlap>=.5*b['cap_area'][j,None,:])
                            owners.append(np.where(assigned.sum(1)==1,assigned.argmax(1),-1) if len(assigned) else np.empty(0,int))
                        f,rb=slices;revpairs={tuple(sorted(p)):rb.start+i for i,p in enumerate(b['pair'][rb])}
                        for i,(a,bp) in enumerate(b['pair'][f]):
                            if a not in mapping or bp not in mapping:continue
                            j,k=mapping[a],mapping[bp];idx=revpairs.get(tuple(sorted((j,k))))
                            if idx is None:continue
                            fown=owners[0][[a,bp]];rown=owners[1][[j,k]];known=bool((fown>=0).all() and (rown>=0).all())
                            # Physical identities are used only to score the completed matching.
                            matched[s].append([f.start+i,idx,known,known and np.array_equal(fown,rown)])
        print(c,rank,ident,flush=True)
    for s,rows in enumerate(matched):
        extra={}
        if measure_rigidity:
            assert not np.isnan(spans[s]).any()
            extra['span']=spans[s]
        np.savez_compressed(root/f'match-{c}-{s}.npz',ids=ids,matches=np.array(rows),**extra)


@torch.inference_mode()
def score(root):
    study=root.parent/'reversed-connection';learn=root.parent/'temporal-connection';ref=json.loads((study/'final.json').read_text())['systems']
    rd=draws(4,16,467817);results={};effects={};gates={};coverage={};archive={}
    for s in (0,1):
        b=read(study/'bank',s);x,base=tensors(b);arrays=[];off=0
        for c in range(4):
            m=np.load(root/f'match-{c}-{s}.npz')['matches'].copy();m[:,:2]+=off;arrays.append(m)
            with np.load(study/'bank'/f'{c}-{s}.npz') as cell:off+=len(cell['y'])
        f,r,known,correct=np.concatenate(arrays).T
        assert len(set(f))==len(f) and len(set(r))==len(r) and not set(f)&set(r)
        coverage[s]=dict(matched=len(f),all_direction_observations=len(base),known=int(known.sum()),correct=int(correct.sum()))
        for arm in ('static','temporal'):
            net=reader().eval();net.load_state_dict(torch.load(learn/'results'/f'{s}-{arm}-8000.pt',weights_only=True,map_location='cpu'))
            native=(base+net(arm_input(x,arm)).flatten()).numpy()
            pooled=native.copy();pooled[f]=pooled[r]=.5*(native[f]+native[r])
            for mode,val in [('native',native),('pooled',pooled)]:
                ans,_=physical_queries(b,val<0,settings=6)
                for d in (0,1):
                    cells=[]
                    for q,g in product((0,1),range(3)):
                        h=ans[:,q,3*d+g].all((1,2));k=f'{s}_{q}_{g}_{d}_{arm}_{mode}';archive[k]=h;results[k]=describe(h,rd);cells.append(h)
                        if mode=='native':assert abs(h.mean()-ref[f'{s}_{q}_{3*d+g}_{arm}-8000']['complete'][0])<1e-9
                    mean=np.mean(cells,0);k=f'{s}_{d}_{arm}_{mode}';archive[k]=mean;results[k]=describe(mean,rd)
                    if mode=='pooled':effects[k]=describe(mean-archive[f'{s}_{d}_{arm}_native'],rd)
            gates[f'{s}_{arm}']=bool(effects[f'{s}_1_{arm}_pooled'][0]>=.10 and effects[f'{s}_0_{arm}_pooled'][0]>=-.05 and min(results[f'{s}_{d}_{arm}_pooled'][0] for d in (0,1))>=.75)
    np.savez_compressed(root/'layouts.npz',**archive);(root/'final.json').write_text(json.dumps(dict(systems=results,effects=effects,gates=gates,coverage=coverage),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);a=p.parse_args()
    if a.cell is None:score(a.root)
    else:match_cell(a.root,a.cell)
