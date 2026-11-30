"""Attribute errors to observable candidate coverage and the two learned votes."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch
from dense_motion.covered_assemblies import stock,visible_tracks,load,model,BindingModel,candidates,patches,batch_scores,patch_scores
from dense_motion.assembly_score import components


@torch.inference_mode()
def trace(root,c):
    home=root.parent;src=home/'covered-assemblies';data=np.load(src/f'cell-{c}.npz')
    panels=[stock(int(i),c,r,trace=True) for r,i in enumerate(data['ids'])]
    rows=[]
    for s in (0,1):
        det=load(home/'near-pair-fit',s,'near');mot=BindingModel('raw').eval();app=model().eval()
        for net,folder,arm in [(mot,'assembly-lesson','observed'),(app,'connector-appearance','full')]:
            net.load_state_dict(torch.load(home/folder/'results'/f'{s}-{arm}.pt',map_location='cpu',weights_only=True))
        for rank,z in enumerate(panels):
            tracks,starts,_=visible_tracks(z,det)
            for o,loc in enumerate(tracks):
                j,w=divmod(o,4);n,edges,x=candidates(loc,np.inf);p=loc[0,:n]
                owners=np.array([0,w//2,w//2+w%2]);anchor=np.full(n,-1)
                dist=cdist(p,z['anchors'][o]);a,b=linear_sum_assignment(np.nan_to_num(dist,nan=1e9))
                good=dist[a,b]<=4;anchor[a[good]]=b[good]
                covered=np.array([np.linalg.norm(p[a]-p[b])<=16 for a,b in edges],dtype=bool)
                if edges:
                    m=batch_scores(mot,np.array(x))<.5
                    raw,ref=[np.array(patches(p,edges,starts[o],empty)) for empty in (z['empty'],z['refs'][j])]
                    a,l=[patch_scores(app,rgb,'full')<.5 for rgb in (raw,ref)]
                else:
                    a=m=l=np.zeros(0,bool);raw=ref=np.empty(0)
                valid=np.array([min(anchor[e],anchor[f])>=0 for e,f in edges],bool)
                truth=valid & np.array([owners[anchor[e]]==owners[anchor[f]] for e,f in edges],bool)
                methods=dict(original=covered&m&a,allpairs=m&a,reference=covered&m&l,
                             cover_oracle=covered&truth,oracle=truth,motion=covered&m,appearance=covered&a)
                pred={k:components(n,[e for e,on in zip(edges,mask,strict=True) if on])[0] for k,mask in methods.items()}
                assert pred['original']==data['counts'][rank,s,o]
                mistakes=dict(motion_veto=int((covered&truth&~m).sum()),appearance_veto=int((covered&truth&~a).sum()),
                    missing=int((~covered&truth).sum()),false_join=int((valid&~truth&covered&m&a).sum()))
                rows.append(dict(rank=rank,stratum=c,seed=s,site=j,world=w,size=rank%2,touching=j==(rank//2)%2,
                                 target=int(owners[-1])+1,complete=bool(len(set(anchor))==n==3 and min(anchor)>=0),
                                 changed_patch=bool(np.any(raw!=ref)),pred=pred,mistakes=mistakes))
    (root/f'cell-{c}.json').write_text(json.dumps(rows)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);parser.add_argument('c',type=int)
    args=parser.parse_args();trace(args.root,args.c)
