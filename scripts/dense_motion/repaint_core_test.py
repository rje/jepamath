"""Independently qualify interior positive and far-background labels from local surface edits."""
import argparse
from pathlib import Path
from collections import Counter
import json
import numpy as np
from scipy.ndimage import binary_dilation,binary_erosion
from dense_motion.local_repaint_teacher import film,scene,PIGMENTS,HELD,Reject

def run(root,c):
    rows=[];ids=[];rejected=Counter();neighborhood=np.ones((3,3),bool)
    for rank in range(8):
        n=3+(rank+c)%2;family=(rank+c)%4
        paint=np.tile(((.95,.54,.12,1.),(.26,.90,.55,1.))[(rank+c)%2],(n,1))
        if family==1:paint[:,:3]=.63
        if family==2:paint[:,:3]=HELD[[0,2]*2][:n]
        if family==3:paint[:,:3]=HELD[0]
        colored=(rank//4+c)%2
        for attempt in range(500):
            ident=474000000+c*200000+rank*1000+attempt
            gray=.98 if np.dot(scene(ident,c).scene.box.color[:3],[.2126,.7152,.0722])<.5 else .02
            coats=(None,(.88,.11,.58,1.) if colored else (gray,gray,gray,1.))
            try:scenes=[film(ident,c,rank,n,paint,coat) for coat in coats];break
            except Reject as ex:rejected[str(ex)]+=1
        else:raise RuntimeError((c,rank,rejected))
        ids.append(ident)
        for q,(z,coat) in enumerate(zip(scenes,coats,strict=True)):
            rgb=z['movies'][[0,-1]][:,[0,4]];orig=z['track_masks'][[0,-1]][:,[0,4]]
            multi=orig.copy();all_masks=np.zeros_like(orig)
            for i in range(n):
                for j,pigment in enumerate((*PIGMENTS,(.01,.01,.01,1.),(.99,.99,.99,1.))):
                    p=paint.copy();p[i]=pigment
                    edit=film(ident,c,rank,n,p,coat,edit=True)
                    if j<2:all_masks[:,:,i]|=abs(rgb.astype(np.int16)-edit['movies'][[0,-1]][:,[0,4]]).max(-1)>10
                    else:multi[:,:,i]|=edit['track_masks'][[0,-1]][:,[0,4],i]
            for w,t in np.ndindex(2,2):
                bg=~binary_dilation(all_masks[w,t].any(0),structure=neighborhood)
                for i,mask in enumerate(all_masks[w,t]):
                    core=binary_erosion(mask,structure=neighborhood)
                    a,b=orig[w,t,i],multi[w,t,i]
                    rows.append([ident,c,n,family,colored,q,w,t,i,core.sum(),(core&a).sum(),(core&b).sum(),a.sum(),b.sum(),(bg&a).sum(),(bg&b).sum()])
            if c==rank==0:
                np.savez_compressed(root/f'example-{q}.npz',rgb=rgb,masks=all_masks,original=orig,multi=multi)
        print(c,rank,ident,sum(rejected.values()),flush=True)
    np.savez_compressed(root/f'{c}.npz',ids=ids,rows=rows)
    (root/f'audit-{c}.json').write_text(json.dumps(dict(ids=ids,rejected=rejected)))

def summarize(root):
    data=np.concatenate([np.load(root/f'{c}.npz')['rows'] for c in range(4)])
    assert len(set(data[:,0]))==32
    result={}
    for c,q,t in np.ndindex(4,2,2):
        a=data[(data[:,1]==c)&(data[:,5]==q)&(data[:,7]==t)]
        assert len(a)==56
        sums=a[:,9:].sum(0)
        pos,one,both,area,marea,wrong,mwrong=map(int,sums)
        groups={(int(i),int(w)):np.all(a[(a[:,0]==i)&(a[:,6]==w),9]>0) for i,w in set(map(tuple,a[:,[0,6]]))}
        nonempty=sum(bool(v) for v in groups.values())
        cover=float(np.mean(a[:,11]/a[:,13]))
        result[f'{c}_{q}_{t}']=dict(positive=pos,original_true=one,multi_true=both,original_area=area,multi_area=marea,original_in_background=wrong,multi_in_background=mwrong,nonempty=nonempty,worlds=len(groups),mean_cap_coverage=cover,
             pass_cell=bool(min(one,both)>=.99*pos and wrong<=.01*area and mwrong<=.01*marea and nonempty>=.95*len(groups) and cover>=.40))
    (root/'final.json').write_text(json.dumps(dict(conditions=result,qualified=all(v['pass_cell'] for v in result.values())),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);a=p.parse_args()
    if a.cell is None:summarize(a.root)
    else:run(a.root,a.cell)
