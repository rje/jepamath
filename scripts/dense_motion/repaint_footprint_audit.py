"""Check reprojection of a physical cap footprint under two additional independent removal coats."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation

from dense_motion.local_repaint_teacher import film, scene, HELD, PIGMENTS, Reject


def run(root,c):
    old=root.parent/'local-repaint-teacher'
    old_ids=json.loads((old/f'audit-{c}.json').read_text())['ids']
    reference=np.load(old/f'{c}.npz')['caps']
    rows=[];ids=[];rejects=Counter()
    for panel in (471,472):
        for rank in range(8):
            n=3+(rank+c)%2
            paint=np.tile(((.95,.54,.12,1.),(.26,.90,.55,1.))[(rank+c)%2],(n,1))
            if (rank//2+c)%2:paint[:,:3]=HELD[[0,2]*2][:n]
            for at in range(500):
                ident=old_ids[rank] if panel==471 else panel*1000000+c*200000+rank*1000+at
                gray=.98 if np.dot(scene(ident,c).scene.box.color[:3],[.2126,.7152,.0722])<.5 else .02
                coats=(None,(gray,gray,gray,1.))
                try:scenes=[film(ident,c,rank,n,paint,coat) for coat in coats];break
                except Reject as exc:
                    if panel==471:raise
                    rejects[str(exc)]+=1
            else:raise RuntimeError((panel,c,rank))
            ids.append(ident)
            for q,(z,coat) in enumerate(zip(scenes,coats,strict=True)):
                rgb=z['movies'][[0,-1]][:,[0,4]]
                sham=film(ident,c,rank,n,paint.copy(),coat)['movies'][[0,-1]][:,[0,4]]
                np.testing.assert_array_equal(sham,rgb)
                masks=[]
                for i in range(n):
                    observed=z['track_masks'][[0,-1]][:,[0,4],i]
                    teacher=np.zeros_like(observed);multi=observed.copy()
                    for step,pigment in enumerate((*PIGMENTS,(.01,.01,.01,1.),(.99,.99,.99,1.))):
                        color=paint.copy();color[i]=pigment
                        changed=film(ident,c,rank,n,color,coat,edit=True)
                        if step<2:
                            crop=changed['movies'][[0,-1]][:,[0,4]]
                            teacher|=abs(rgb.astype(np.int16)-crop).max(-1)>10
                        else:
                            multi|=changed['track_masks'][[0,-1]][:,[0,4],i]
                    masks.append(teacher)
                    for w,t in np.ndindex(2,2):
                        a,b,m=teacher[w,t],observed[w,t],multi[w,t]
                        extra=a&~b
                        base=(a&b).sum()/(a|b).sum()
                        audit=(a&m).sum()/(a|m).sum()
                        if panel==471:
                            ix=(reference[:,0]==ident)&(reference[:,3]==q)&(reference[:,4]==w)&(reference[:,5]==t)&(reference[:,6]==i)
                            assert ix.sum()==1 and np.isclose(reference[ix,7].item(),base)
                        rows.append([ident,c,q,w,t,i,base,audit,extra.sum(),(extra&m).sum(),
                                     (a&~binary_dilation(m,structure=np.ones((3,3),bool))).sum(),(m&~a).sum(),a.sum(),m.sum()])
                masks=np.stack(masks,axis=2);sets=(masks.sum(2)<=1).all((2,3))&(masks.sum((3,4))>=12).all(2)
                for row in rows[-4*n:]:row.append(int(sets[int(row[3]),int(row[4])]))
            print(panel,c,rank,ident,flush=True)
    np.savez_compressed(root/f'{c}.npz',ids=ids,rows=rows)
    (root/f'audit-{c}.json').write_text(json.dumps(dict(ids=ids,rejected=rejects)))


def summarize(root):
    a=np.concatenate([np.load(root/f'{c}.npz')['rows'] for c in range(4)])
    stats={};gates={}
    for panel in (471,472):
        v=a[(a[:,0]//1000000)==panel]
        assert len(set(v[:,0]))==32
        checks=[]
        for c,q,t in np.ndindex(4,2,2):
            u=v[(v[:,1]==c)&(v[:,2]==q)&(v[:,4]==t)]
            good=(u[:,6:8]>=.8).sum(0)
            sets=np.unique(u[:,[0,3,14]],axis=0);assert len(sets)==16
            stats[f'{panel}_{c}_{q}_{t}']=dict(n=len(u),original=int(good[0]),multi=int(good[1]),complete_sets=int(sets[:,2].sum()),sets=len(sets),
                                 external=int(u[:,8].sum()),confirmed=int(u[:,9].sum()),distant=int(u[:,10].sum()),missed=int(u[:,11].sum()),teacher=int(u[:,12].sum()),footprint=int(u[:,13].sum()))
            checks.append((good/len(u)>=.95)&(sets[:,2].mean()>=.95))
        gates[panel]=np.all(checks,0).tolist()
    (root/'final.json').write_text(json.dumps(dict(conditions=stats,passes=gates),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int)
    a=p.parse_args()
    if a.cell is None:summarize(a.root)
    else:run(a.root,a.cell)
