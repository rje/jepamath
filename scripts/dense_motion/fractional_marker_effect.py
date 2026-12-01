"""Does a mathematically vulnerable fractional teacher mark disappear in student output?"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from dense_motion.center_readout_score import locations
from dense_motion.repaint_student_fit import ARMS,model


def assigned(points,found):
    hit=np.zeros(len(points),bool)
    if len(points) and len(found):
        dist=cdist(points,found);ok=dist<=2.
        i,j=linear_sum_assignment(np.where(ok,dist,(1+min(dist.shape))*3.))
        hit[i]=ok[i,j]
    return hit


def recall(table):
    return table[...,0]/np.maximum(table[...,1],1)


@torch.inference_mode()
def run(root):
    source=root.parent/'native-repaint-student'
    with np.load(source/'upload/observations.npz') as d:
        frames=torch.from_numpy(d['rgb'][:,1].copy().reshape(-1,128,128,3))
        points=d['points'][:,:,1,:,0]
    n=points.shape[1]
    counts=np.zeros((n,2,4,2,2),int);keep=np.ones((128,128),bool)
    cuts=json.loads((root.parent/'center-readout-481/thresholds.json').read_text())
    for s in (0,1):
        cut=cuts[str(s)]['centroid']['threshold']
        paths=[source/'upload'/f'start-{s}.pt',*[source/'results'/f'{s}-{arm}.pt' for arm in ARMS]]
        for a,path in enumerate(paths):
            det=model().eval()
            det.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            for chunk,tensor in enumerate(frames.split(16)):
                hm=det(tensor)[:,0].sigmoid().numpy()
                for k,heat in enumerate(hm):
                    i,j=divmod(chunk*16+k,8)
                    ref=points[s,i,j];ref=ref[ref[:,0]>=0]
                    vulnerable=np.exp(-((ref-np.rint(ref))**2).sum(1)/8)<.95
                    hit=assigned(ref,locations(heat,keep,'centroid',cut))
                    for v in (0,1):
                        cand=vulnerable==bool(v)
                        counts[i,s,a,v]+=[(hit&cand).sum(),cand.sum()]
    idx=np.random.default_rng(572).integers(n,size=(10000,n))
    result={}
    for s in (0,1):
        v=counts[:,s];totals=v.sum(0);rates=recall(totals)
        # Contrast ordinary minus vulnerable for each treatment difference relative to incumbent.
        diff=rates-rates[0];contrast=diff[:,0]-diff[:,1]
        samp=recall(v[idx].sum(1))
        dd=samp-samp[:,:1];boot=dd[:,:,0]-dd[:,:,1]
        low,high=np.quantile(boot,[.025,.975],axis=0)
        result[s]=dict(totals=totals.tolist(),recall=rates.tolist(),difference_vs_incumbent=diff.tolist(),
                       phase_penalty=contrast.tolist(),lower=low.tolist(),upper=high.tolist(),
                       qualifies=bool(totals[1,1,1]>=100 and diff[1,1]<=-.05 and contrast[1]>=.05 and low[1]>0))
    (root/'actual.json').write_text(json.dumps(dict(models=['incumbent',*ARMS],phases=['ordinary','vulnerable'],
                systems=result,qualifies=result[1]['qualifies']),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
