"""Audit transitive physical labels with fixed image crops and an evaluator-only neighbor graph."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from dense_motion.marked_lift import render
from dense_motion.repaint_center_data import center, coatings,settings
from dense_motion.four_cap_transfer import patches
from dense_motion.connector_coat_score import system,scores,bounds
from dense_motion.connector_coat_data import label_graph


def neighbors(n,c,rank):
    parents=np.arange(n-1)
    if n==4 and (rank+c)%2:parents[2]=1
    return {(int(p),j+1) for j,p in enumerate(parents)}


def trace(root,c):
    bank=root.parent/'connector-coat-486'
    z=np.load(bank/f'{c}.npz')
    output=[]
    nets=[system(bank,s,'varied') for s in (0,1)]
    for rank,ident in enumerate(z['ids']):
        n=3+(rank//4+c)%2;paint=settings(c+101,rank,n,True);near=neighbors(n,c,rank)
        for q,coat in enumerate(coatings(ident,c,rank,True)):
            film=render(ident,c,rank,n,paint,coat)
            cache={}
            def crop(d,w,w2,u,v):
                key=d,w,w2,u,v
                if key not in cache:
                    pts=np.array([center(m) for m in film['track_masks'][w,4*d]])
                    cache[key]=patches(pts,[(u,v)],film['movies'][w2,4*d],film['empty'])[0]
                return cache[key]
            for s,net in enumerate(nets):
                p=z['pairs'];p=p[p[:,1]==s];sel=np.flatnonzero(p[:,0]==ident)
                # The native sample index in the cell array is stable across connector paints.
                raw=np.load(bank/f'paired-{c}-{s}.npz')['pictures'][sel,q]
                p=p[sel];native=scores(net,raw,'full') if len(raw) else []
                lookup={tuple(map(int,row[2:6])):i for i,row in enumerate(p)}
                pairs=[];meta=[]
                for (d,w,u,v),i in lookup.items():
                    for bit in range(n-1):
                        w2=w|(1<<bit)
                        if w2==w:continue
                        j=lookup.get((d,w2,u,v))
                        if j is None or p[i,6]==p[j,6]:continue
                        assert p[i,6]==0 and p[j,6]==1
                        a,b=crop(d,w,w,u,v),crop(d,w,w2,u,v)
                        delta=abs(a[:3].astype(np.int16)-b[:3]).max(0)
                        pairs.extend((a,b))
                        meta.append([ident,s,q,d,w,w2,u,v,int((u,v) in near),int((delta>0).sum()),int((delta>10).sum()),
                                     native[i]<.5<=native[j],native[j]>native[i]])
                if pairs:
                    probs=scores(net,np.asarray(pairs),'full').reshape(-1,2)
                    output.extend([row+[a<.5<=b,b>a] for row,(a,b) in zip(meta,probs)])
        print(c,rank,ident,flush=True)
    np.savez_compressed(root/f'{c}.npz',rows=output)


def graph(root,s):
    source=root.parent/'recovered-regions';net=system(source,s,'varied');out={}
    for file in sorted(source.glob('487*.npz')):
        ident=int(file.stem);c=(ident%1000000)//200000;rank=(ident%200000)//1000
        n=3+(rank//4+c)%2;near=neighbors(n,c,rank)
        with np.load(file) as z:
            for q in (0,1):
                pre=f'{s}_{q}_1_'
                keys=[k[:-4] for k in z.files if k.startswith(pre) and k.endswith('_rgb')]
                rows=[{k:z[g+'_'+k] for k in ('rgb','pair','y','anchor','ov','area','truth')} for g in keys]
                raw=np.concatenate([r['rgb'] for r in rows]);pred=scores(net,raw,'full')<.5 if len(raw) else []
                kept=defaultdict(list);offset=0
                for r in rows:
                    end=offset+len(r['pair']);v=np.asarray(pred[offset:end],bool);offset=end
                    # A unique physical query anchor identifies each endpoint without changing its region.
                    owner=[np.flatnonzero(r['anchor']==i) for i in range(len(r['ov']))]
                    neighbor=np.array([len(owner[a])!=1 or len(owner[b])!=1 or tuple(sorted((owner[a][0],owner[b][0]))) in near for a,b in r['pair']],bool)
                    for arm,join in [('model',v),('lift',r['y']==0)]:
                        for restricted,chosen in enumerate((join,join&neighbor)):
                            key=f'{q}_{arm}_{restricted}';kept[key].append(label_graph(len(owner),r['pair'],chosen,r['anchor'],r['ov'],r['area'],r['truth']))
                for k,values in kept.items():out.setdefault(k,[]).append(float(all(values)))
    assert all(len(v)==64 for v in out.values())
    seed={}
    rd=np.random.default_rng(487816).integers(64,size=(10000,64))
    for q in (0,1):
        for arm in ('model','lift'):
            a,b=[np.asarray(out[f'{q}_{arm}_{i}']) for i in (0,1)]
            seed[f'{q}_{arm}']=dict(native=int(a.sum()),neighbor=int(b.sum()),change=bounds(b-a,rd))
    (root/f'graph-{s}.json').write_text(json.dumps(seed,indent=2)+'\n')


def score(root):
    rows=np.concatenate([np.load(root/f'{c}.npz')['rows'] for c in range(4)])
    out={}
    for s,q,near in np.ndindex(2,2,2):
        a=rows[(rows[:,1]==s)&(rows[:,2]==q)&(rows[:,8]==near)]
        vals=[]
        for ident in np.unique(a[:,0]):
            b=a[a[:,0]==ident]
            vals.append(np.column_stack((b[:,9]==0,b[:,10]==0,b[:,10],b[:,11:])).mean(0))
        out[f'{s}_{q}_{near}']=dict(layouts=len(vals),comparisons=len(a),**dict(zip(('identical','no_change_over_ten','pixels_over_ten','native_both','native_rank','fixed_both','fixed_rank'),np.mean(vals,0))))
    (root/'final.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);g=p.add_mutually_exclusive_group();g.add_argument('--cell',type=int);g.add_argument('--graph',type=int);a=p.parse_args()
    if a.cell is not None:trace(a.root,a.cell)
    elif a.graph is not None:graph(a.root,a.graph)
    else:score(a.root)
