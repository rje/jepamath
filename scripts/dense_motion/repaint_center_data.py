"""Produce paired ordinary pictures and cap centers measured from filmed, one-at-a-time repaints."""
import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np
from scipy.spatial.distance import pdist
from dense_motion.local_repaint_teacher import PIGMENTS, HELD, Reject, scene
from dense_motion.four_cap_transfer import build_chain,window
from dense_motion.mixed_paint_lesson_data import paints


def center(mask):
    yx=np.argwhere(mask)
    return yx[((yx-yx.mean(0))**2).sum(1).argmin()]


def settings(c,rank,n,held):
    family=(rank+c)%4
    color=np.tile(((.95,.54,.12,1.),(.26,.90,.55,1.))[(rank+c)%2],(n,1))
    if held:
        color[:,:3]=(.63,.63,.63) if family==0 else HELD[0 if family==1 else 2]
        if family>=2:color[::2,:3]=HELD[family-2]
    elif family==3:
        color[:,:3]=.60
    elif family:
        palette,_=paints(c+78,rank)
        color[:]=palette[0]
        if family==2:color[1::2]=palette[1]
    return color


def physical(ident,c,rank,n,color,coat,*,edit=False):
    graph=None if n!=4 else ('bend','branch')[(rank//3+c)%2]
    return build_chain(ident,c,rank,(.85,1.15)[(rank//2+c)%2],bool(((rank//2)^(rank//4)^c)%2) if ident//1000000==476 else bool((rank//4+c)%2),n,
                       graph=graph,paired_five=n==5,nudge=True,nudge_scale=(.48,1.)[(rank+c)%2],
                       paint_override=color,track_evidence=True,cap_evidence=True,link_paint=coat,
                       require_cap_visibility=not edit)


def coatings(ident,c,rank,held):
    gray=.98 if np.dot(scene(ident,c).scene.box.color[:3],[.2126,.7152,.0722])<.5 else .02
    if (rank//2+c)%2:
        if held:rgb=(.88,.11,.58)
        else:rgb=tuple(paints(c+123,rank)[0][0,:3])
        other=(*rgb,1.)
    else:other=(gray,gray,gray,1.)
    return None,other


def collect(root,c,held,panel=None):
    dest=root/('held' if held else 'train');dest.mkdir(parents=True,exist_ok=True)
    records={k:[] for k in ('ids','rgb','points','actual','keep','empty','count')}
    audit=[];bad=Counter()
    panel=(477 if held else 476) if panel is None else panel
    if panel not in ((477,481,482) if held else (476,)):raise ValueError(panel)
    for rank in range(8 if panel==481 else (16 if held else 24)):
        sizes=((3,4) if panel==481 else (3,4,5)) if held else (3+(rank//4+c)%2,)
        for at in range(1000):
            ident=panel*1000000+c*200000+rank*1000+at
            coats=coatings(ident,c,rank,held and panel!=481);films={}
            try:
                for n in sizes:
                    color=settings(c,rank,n,held and panel!=481)
                    for q,coat in enumerate(coats):films[n,q]=physical(ident,c,rank,n,color,coat)
                break
            except Reject as exc:bad[str(exc)]+=1
        else:raise RuntimeError((panel,c,rank,bad))
        by={k:[] for k in ('rgb','points','actual')}
        for n in sizes:
            pairs=[(w,t) for w in (0,2**(n-1)-1) for t in (0,4)]
            if not held:
                pairs[1]=((rank//2+c)%(2**(n-1)),4)
                pairs[2]=((rank//3+c+1)%(2**(n-1)),0)
            ww,tt=np.array(pairs).T
            family={k:[] for k in by}
            for q,coat in enumerate(coats):
                z=films[n,q];rgb=z['movies'][ww,tt];foot=z['track_masks'][ww,tt]
                actual=np.array([[center(m) for m in masks] for masks in foot])
                if held:pts=actual
                else:
                    marks=[]
                    for i in range(n):
                        union=np.zeros(rgb.shape[:3],bool)
                        for pigment in PIGMENTS:
                            paint=settings(c,rank,n,False);paint[i]=pigment
                            e=physical(ident,c,rank,n,paint,coat,edit=True)
                            union|=abs(rgb.astype(np.int16)-e['movies'][ww,tt]).max(-1)>10
                        if not union.any((1,2)).all():raise RuntimeError(('invisible repaint',ident,q,i))
                        marks.append([center(m) for m in union])
                    pts=np.array(marks).transpose(1,0,2)
                    for v,(seen,ref) in enumerate(zip(pts,actual,strict=True)):
                        cap=foot[v];ok=cap[np.arange(n),seen[:,0],seen[:,1]]
                        audit.append([ident,q,n,int(ok.sum()),int((np.linalg.norm(seen-ref,axis=1)<=2).sum()),len(set(map(tuple,seen))),float(pdist(seen).min())])
                family['rgb'].append(rgb)
                for k,val in [('points',pts),('actual',actual)]:
                    family[k].append(np.pad(val,((0,0),(0,5-n),(0,0)),constant_values=-1).astype(np.int16))
            for k in by:by[k].append(family[k])
        for k in by:records[k].append(by[k])
        records['ids'].append(ident);records['count'].append(sizes)
        records['empty'].append(z['empty']);records['keep'].append(window(z))
        print(c,rank,ident,sum(bad.values()),flush=True)
    np.savez_compressed(dest/f'{c}.npz',**records)
    (dest/f'audit-{c}.json').write_text(json.dumps(dict(ids=records['ids'],rejected=bad,coverage=audit))+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('cell',type=int);p.add_argument('--held',action='store_true')
    p.add_argument('--panel',type=int);a=p.parse_args();collect(a.root,a.cell,a.held,a.panel)
