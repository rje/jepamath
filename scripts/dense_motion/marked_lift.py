"""Test object membership using the disappearance of a local visible mark after real lifts."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from dense_motion.visible_connector_pilot import settings,coatings,build_chain,queries,Reject
from dense_motion.local_repaint_teacher import PIGMENTS


def render(ident,c,rank,n,paint,coat,edit=False):
    return build_chain(ident,c,rank,(.85,1.15)[(rank//2+c)%2],False,n,graph=('bend','branch')[(rank+c)%2] if n==4 else None,nudge=False,
                       cap_evidence=True,track_evidence=True,end_departures=True,paint_override=paint,link_paint=coat,require_cap_visibility=not edit)


def diff(a,b):return abs(a.astype(np.int16)-b).max(-1)>10


def collect(root,c):
    old=json.loads((root.parent/'visible-connector-pilot'/f'audit-{c}.json').read_text())['ids']
    rows=[];rejected=Counter()
    for panel in (483,484):
        for rank in range(8):
            n=3+(rank//4+c)%2;paint=settings(c+101,rank,n,False)
            for attempt in range(1000):
                ident=old[rank] if panel==483 else panel*1000000+c*200000+rank*1000+attempt
                cs=coatings(ident,c,rank,False)
                try:films=[render(ident,c,rank,n,paint,coat) for coat in cs];break
                except Reject as exc:
                    if panel==483:raise
                    rejected[str(exc)]+=1
            else:raise RuntimeError((c,rank,rejected))
            for q,(z,coat) in enumerate(zip(films,cs,strict=True)):
                views=(z,dict(z,movies=z['movies'][:,::-1].copy(),departures=z['end_departures'],cap_masks=z['track_masks'][:,-1]))
                ref={}
                for d,view in enumerate(views):
                    for w in range(len(z['movies'])):
                        try:ref[d,w]=queries(view,w)[1]
                        except Reject:ref[d,w]=np.full(n,-1)
                for i in range(n):
                    alt=[]
                    for pigment in PIGMENTS:
                        p=paint.copy();p[i]=pigment;alt.append(render(ident,c,rank,n,p,coat,True))
                    for d,post in enumerate(('departures','end_departures')):
                        t=4*d
                        for w in range(len(z['movies'])):
                            before=diff(alt[0]['movies'][w,t],z['movies'][w,t])|diff(alt[1]['movies'][w,t],z['movies'][w,t])
                            after=diff(alt[0][post][w],z[post][w])|diff(alt[1][post][w],z[post][w])
                            area=int(before.sum());ret=(after&before).sum((1,2))/max(area,1)
                            vanished=ret<=.10;other=ret>=.90
                            known=area>=12 and vanished.sum()==1 and np.all(vanished|other)
                            owner=int(vanished.argmax()) if known else -1
                            rows.append([panel,ident,q,d,w,i,n,len(ret),area,owner,ref[d,w][i],ret.min(),np.sort(ret)[1] if len(ret)>1 else 1])
            print(panel,c,rank,ident,flush=True)
    np.savez_compressed(root/f'{c}.npz',rows=rows)
    (root/f'audit-{c}.json').write_text(json.dumps(dict(rejected=rejected)))

def score(root):
    a=np.concatenate([np.load(root/f'{c}.npz')['rows'] for c in range(4)]);out={}
    for panel in (483,484):
        v=a[a[:,0]==panel];ids=np.unique(v[:,1]);assert len(ids)==32
        checks=[];failed=[];missing=0
        for ident in ids:
            layout=v[v[:,1]==ident];good=True
            for w in np.unique(layout[:,4]):
                cells=[]
                for q,d in np.ndindex(2,2):
                    z=layout[(layout[:,2]==q)&(layout[:,3]==d)&(layout[:,4]==w)]
                    owners=z[np.argsort(z[:,5]),9].astype(int)
                    resolved=np.all(owners>=0) and len(set(owners))==z[0,7]
                    good=good and resolved;missing+=int(not resolved);cells.append(owners)
                good=good and all(np.array_equal(cells[0],cell) for cell in cells[1:])
            checks.append(good)
            if not good:failed.append(int(ident))
        ok=(v[:,9]>=0)&(v[:,10]>=0);same=int((v[ok,9]==v[ok,10]).sum());n=int(ok.sum())
        out[panel]=dict(layouts=len(ids),complete=int(sum(checks)),failed=failed,unverified_worlds=missing,
                        marked_caps=len(v),unverified_caps=int((v[:,9]<0).sum()),comparable=n,agreed=same,
                        qualified=bool(sum(checks)>=.95*len(ids) and n>0 and same>=.99*n))
    (root/'final.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);a=p.parse_args()
    if a.cell is None:score(a.root)
    else:collect(a.root,a.cell)
