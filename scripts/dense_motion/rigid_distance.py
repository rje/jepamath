"""Distance variation compared with its training quantile on jointly departing regions."""
import argparse,json
from pathlib import Path
import numpy as np
from dense_motion.crowded_binding_fit import read
from dense_motion.crowded_binding_data import candidates
from dense_motion.two_groups_score import greedy


def variation(x):
    if not len(x):return np.array([])
    x=np.asarray(x)
    measured=(x[:,:,0,2]>0)&(x[:,:,1,2]>0)
    dist=32*np.linalg.norm(x[:,:,0,:2]-x[:,:,1,:2],axis=-1)
    hi=np.where(measured,dist,-np.inf).max(1)
    lo=np.where(measured,dist,np.inf).min(1)
    return np.where(measured.sum(1)>=2,hi-lo,np.inf)


def reference(root):
    info={}
    for s in (0,1):
        bank=read(root/'upload',s)
        assert np.all(bank['ids']//1000000==409)
        x=variation(bank['x'])
        rigid=x[(bank['y']==0)&np.isfinite(x)]
        info[str(s)]=dict(threshold=float(np.quantile(rigid,.95)),observed_rigid=len(rigid),
                          total_rigid=int((bank['y']==0).sum()))
    return info


def tally(pts,threshold):
    n,pairs,x=candidates(pts)
    edges=[(score,a,b) for score,(a,b) in zip(variation(x),pairs,strict=True) if score<=threshold]
    return n-len(greedy(edges))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('training',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(reference(a.training),indent=2)+'\n')
