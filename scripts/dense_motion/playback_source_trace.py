"""Trace actual reverse-playback errors through matched observed edges with the same physical endpoints."""
from pathlib import Path
import argparse
import json
from collections import defaultdict
from itertools import product
import numpy as np
from dense_motion.temporal_connection_score import decisions,read,physical_queries,draws,describe


def match(b):
    table={}
    rows={};off=region=0
    for j,(ident,q,g,w,n,k,known) in enumerate(b['rows']):
        sl=slice(off,off+k);rr=slice(region,region+n);off+=k;region+=n
        overlap=b['cap_overlap'][rr];region_area=b['region_area'][rr]
        valid=(overlap>=.5*region_area[:,None])&(overlap>=.5*b['cap_area'][j,None,:])
        own=np.where(valid.sum(1)==1,valid.argmax(1),-1) if n else np.empty(0,int)
        keys=defaultdict(list)
        for i,(a,d) in enumerate(b['pair'][sl]):
            x,y=own[a],own[d]
            if x>=0 and y>=0 and x!=y:keys[tuple(sorted((x,y)))].append(sl.start+i)
        rows[ident,q,g,w]=sl;table[ident,q,g,w]=keys
    assert off==len(b['y']) and region==len(b['region_area'])
    fwd=[];rev=[];counts={}
    for (ident,q,g,w),r in table.items():
        if g<3:continue
        f=table[ident,q,g-3,w];sl=rows[ident,q,g,w]
        nmatch=0
        for key,later in r.items():
            early=f.get(key,[])
            if len(early)==len(later)==1:
                fwd.append(early[0]);rev.append(later[0]);nmatch+=1
        count=counts.setdefault(f'{q}_{g-3}',[0,0]);count[0]+=nmatch;count[1]+=int(sl.stop-sl.start)
    f=np.array(fwd,int);r=np.array(rev,int);assert len(set(r))==len(r) and len(set(f))==len(f)
    known=np.isfinite(b['y'][f])&np.isfinite(b['y'][r]);np.testing.assert_array_equal(b['y'][r[known]],b['y'][f[known]])
    return f,r,counts


def run(root):
    scores={};coverage={};rd=draws(4,16,467817);reference=json.loads((root/'final.json').read_text())['systems']
    for s in (0,1):
        b=read(root/'bank',s);f,r,counts=match(b);coverage[s]=counts;native={}
        for key,cols in [('native',()),('motion',('motion',)),('rgb',('features','available')),('both',('features','available','motion'))]:
            obs=dict(b)
            for col in cols:
                x=b[col].copy();x[r]=b[col][f];obs[col]=x
            v=decisions(root.parent/'temporal-connection',obs,s,True)['temporal-8000']
            h,_=physical_queries(b,v,settings=6)
            cells=[]
            for q,g in product((0,1),range(3)):
                forward=h[:,q,g].all((1,2));reverse=h[:,q,g+3].all((1,2))
                if key=='native':
                    assert np.isclose(forward.mean(),reference[f'{s}_{q}_{g}_temporal-8000']['complete'][0])
                    assert np.isclose(reverse.mean(),reference[f'{s}_{q}_{g+3}_temporal-8000']['complete'][0])
                    native[q,g]=reverse
                scores[f'{s}_{q}_{g}_{key}']=dict(reverse=describe(reverse,rd),vs_native=describe(reverse.astype(float)-native[q,g],rd))
                cells.append(reverse.astype(float))
            vec=np.mean(cells,axis=0)
            if key=='native':base=vec
            scores[f'{s}_{key}']=dict(reverse=describe(vec,rd),vs_native=describe(vec-base,rd))
    (root/'trace.json').write_text(json.dumps(dict(systems=scores,coverage=coverage),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
