"""Independently verify the identities underneath the inferred five-frame pair trajectories."""
import argparse
from pathlib import Path
import json
from itertools import product
import numpy as np
import torch
from dense_motion.temporal_connection_held import HELD,REGIMES,build_chain,networks
from dense_motion.four_cap_transfer import observed_pairs
from dense_motion.temporal_connection_score import decisions


@torch.inference_mode()
def audit(root,c):
    folder=root/'branches';dest=root/'track-audit';dest.mkdir(exist_ok=True)
    nets=[networks(root.parent/'mixed-paint-lesson',s,False)[0] for s in (0,1)]
    ids=json.loads((folder/f'audit-{c}.json').read_text())['ids'];palette=np.c_[HELD[[0,2]],np.ones(2)]
    banks=[np.load(folder/f'{c}-{s}.npz') for s in (0,1)]
    lookup=[]
    for b in banks:
        d={};off=0
        for ident,q,g,w,n,k,_ in b['rows']:
            d[ident,q,g,w]=slice(off,off+k);off+=k
        assert off==len(b['y']);lookup.append(d)
    audit=[[] for s in (0,1)]
    for rank in (0,5,10,15):
        ident=ids[rank];scale=(.85,1.15)[rank%2];strength=(.48,1.)[(rank//2+c)%2]
        ix=np.ones(4,int);ix[1]=0;ix[(0,2,3)[(rank+c)%3]]=0;coat=palette[ix if (rank+c)%2==0 else 1-ix]
        for q,p in enumerate((None,coat)):
            for g,(touch,nudge) in enumerate(REGIMES[:3]):
                z=build_chain(ident,c,rank,scale,touch,4,nudge=nudge,nudge_scale=strength,graph='branch',paint_override=p,track_evidence=True)
                for s,det in enumerate(nets):
                    b=banks[s]
                    for w,(_,pairs,x,_,y,_,ms) in enumerate(observed_pairs(z,det,return_masks=True)):
                        sl=lookup[s][ident,q,g,w];np.testing.assert_array_equal(y,b['y'][sl])
                        if not pairs:continue
                        np.testing.assert_array_equal(pairs,b['pair'][sl])
                        centers=np.array([np.argwhere(m).mean(0) for m in ms]);truth=z['track_masks'][w]
                        for i,(a,d) in enumerate(pairs):
                            feat=x[i][:5,:2];xy=np.rint(32*feat[:,:,:2]+centers[[a,d]].mean(0)).astype(int)
                            hit=truth[np.arange(5)[:,None],:,xy[:,:,0],xy[:,:,1]]
                            # Advanced indexing produces (time, endpoint, physical cap).
                            assert hit.shape==(5,2,4) and (hit.sum(2)<=1).all()
                            valid=feat[:,:,2].astype(bool);found=hit.any(2)&valid
                            owner=np.where(found,hit.argmax(2),-1)
                            missing=not valid.all();outside=bool((valid&~found).any())
                            switch=bool(((owner!=owner[:1])&found&found[:1]).any())
                            stable=bool(found.all() and not switch and owner[0,0]!=owner[0,1])
                            audit[s].append([sl.start+i,ident,q,g,w,stable,missing,outside,switch])
    for s,rows in enumerate(audit):np.savez_compressed(dest/f'{c}-{s}.npz',rows=np.array(rows))


def summarize(root,finished):
    out={}
    for s in (0,1):
        records={}
        for c in range(4):
            b=dict(np.load(root/'branches'/f'{c}-{s}.npz'));v=decisions(root,b,s,finished)
            a=np.load(root/'track-audit'/f'{c}-{s}.npz')['rows'];ix=a[:,0];truth=b['y'][ix];assert len(set(a[:,1]))==4
            records.setdefault('audit',[]).append(a);records.setdefault('truth',[]).append(truth)
            for name,decision in v.items():records.setdefault(name,[]).append((~decision[ix])==truth)
        z={k:np.concatenate(v) for k,v in records.items()};a=z.pop('audit');truth=z.pop('truth')
        for q,g in product((0,1),range(3)):
            flag=(a[:,2]==q)&(a[:,3]==g)
            info=dict(pairs=int(flag.sum()),known=int(np.isfinite(truth[flag]).sum()))
            for i,label in enumerate(('stable','missing','outside','switch'),start=5):info[label]=int(a[flag,i].sum())
            for name,hits in z.items():
                result={}
                for stable in (0,1):
                    sel=flag&(a[:,5]==stable)&np.isfinite(truth)
                    result[str(stable)]=[int(hits[sel].sum()),int(sel.sum())]
                info[name]=result
            out[f'{s}_{q}_{g}']=info
    (root/('track-final.json' if finished else 'track-baseline.json')).write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--finished',action='store_true');a=p.parse_args()
    if a.cell is None:summarize(a.root,a.finished)
    else:audit(a.root,a.cell)
