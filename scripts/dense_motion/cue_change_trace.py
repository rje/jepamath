"""Trace a one-edge physical release by crossing native RGB and native trajectory evidence."""
import argparse
import json
from pathlib import Path
from itertools import product
import numpy as np
import torch
from dense_motion.endpoint_motion_score import read,Reader,inputs,draws,describe


@torch.inference_mode()
def run(root):
    rd=draws(4,16,479819);stats={};coverage={};archive={}
    for s in (0,1):
        b=read(root.parent/'endpoint-motion-held/bank',s);net=Reader().eval()
        net.load_state_dict(torch.load(root/'results'/f'{s}-trajectory-8000.pt',weights_only=True,map_location='cpu'))
        table={};ofs=regs=0
        for i,(ident,q,g,w,n,k,_) in enumerate(b['rows']):
            r=slice(regs,regs+n);sl=slice(ofs,ofs+k)
            overlap=b['cap_overlap'][r]
            ok=(overlap>=.5*b['cap_area'][i])&(overlap>=.5*b['region_area'][r,None])
            own=np.where(ok.sum(1)==1,ok.argmax(1),-1) if n else np.empty(0,int)
            matches={}
            for j,(a,h) in enumerate(b['pair'][sl]):
                u,v=sorted((int(own[a]),int(own[h])))
                if u<0 or v==u:continue
                key=(u,v);matches[key]=None if key in matches else ofs+j
            table[ident,q,g,w]={k:v for k,v in matches.items() if v is not None}
            ofs+=k;regs+=n
        ix=[];cells=[];counts={}
        for rank,ident in enumerate(b['ids']):
            for q,g,w,bit in product((0,1),range(6),range(8),range(3)):
                if w&(1<<bit):continue
                v=w+(1<<bit);first=table[ident,q,g,w];other=table[ident,q,g,v]
                key=f'{q}_{g}';den=counts.setdefault(key,[0,0,0])
                for cap in first.keys()&other.keys():
                    a,h=first[cap],other[cap];den[0]+=1
                    if b['y'][a]!=0 or b['y'][h]!=1:continue
                    den[1]+=1
                    if not (b['available'][[a,h]]).all():continue
                    ix.append((a,h));cells.append((rank,q,g));den[2]+=1
        ix=np.asarray(ix);cells=np.asarray(cells);pred={}
        for rgb,geom in product((0,1),repeat=2):
            f=ix[:,rgb];p=ix[:,geom]
            obs=inputs(b['features'][f],b['available'][f],b['geometry'][p])
            pred[rgb,geom]=torch.cat([net(chunk) for chunk in obs.split(1024)]).numpy()
        ll,lg,rl,rg=[pred[key].astype(float) for key in ((0,0),(0,1),(1,0),(1,1))]
        app=.5*(rl-ll+rg-lg);geo=.5*(lg-ll+rg-rl)
        np.testing.assert_allclose(app+geo,rg-ll,rtol=1e-8,atol=1e-8)
        metrics={'rank_correct':rg>ll,'both_decisions':(ll<0)&(rg>=0),'total':rg-ll,'rgb':app,'geometry':geo}
        coverage[s]=counts
        for q,g in product((0,1),range(6)):
            mask=(cells[:,1]==q)&(cells[:,2]==g);group=cells[mask,0];nobs=np.bincount(group,minlength=64)
            for m,value in metrics.items():
                sums=np.bincount(group,weights=value[mask],minlength=64)
                avg=np.divide(sums,nobs,out=np.full(64,np.nan),where=nobs>0);k=f'{s}_{q}_{g}_{m}';archive[k]=avg
                valid=~np.isnan(avg);assert valid.any()
                boot=np.nanmean(avg[rd],axis=1)
                stats[k]=[float(avg[valid].mean()),*map(float,np.quantile(boot,[.025,.975]))]
            coverage[s][f'{q}_{g}'].append(int((nobs>0).sum()))
    np.savez_compressed(root/'cue-change-layouts.npz',**archive)
    (root/'cue-change.json').write_text(json.dumps(dict(coverage=coverage,systems=stats),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    run(p.parse_args().root)
