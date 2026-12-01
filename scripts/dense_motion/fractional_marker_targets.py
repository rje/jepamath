"""Measure whether rasterized Gaussian targets survive the native readout thresholds."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from dense_motion.center_readout_score import locations
from dense_motion.repaint_center_fit import heatmaps
from dense_motion.repaint_student_score import matched_count


def crop(points):
    if not len(points):return np.zeros((1,1),np.float32),np.array([0,0])
    lo=np.maximum(0,np.floor(points.min(0)).astype(int)-2)
    hi=np.minimum(128,np.ceil(points.max(0)).astype(int)+3)
    y,x=np.mgrid[lo[0]:hi[0],lo[1]:hi[1]].astype('f')
    dist=(y[None]-points[:,0,None,None])**2+(x[None]-points[:,1,None,None])**2
    return np.exp(-dist/8).max(0),lo


def score(root):
    with np.load(root.parent/'native-repaint-student/upload/observations.npz') as d:
        points=d['points']
    thresholds=json.loads((root.parent/'center-readout-481/thresholds.json').read_text())
    results={}
    for seed,coat in np.ndindex(2,2):
        cutoff=thresholds[str(seed)]['centroid']['threshold']
        # The matched arm uses the tray reference for both coatings. The self arm 
        # supplies each coating's own native centers; record both for comparison.
        for arm in (0,1):
            source=points[seed,:,coat,:,arm]
            for rounded in (False,True):
                totals=np.zeros(7,int);entire=0
                for i,layout in enumerate(source):
                    good=True
                    for k,frame in enumerate(layout):
                        ref=frame[frame[:,0]>=0];centers=np.rint(ref) if rounded else ref
                        raster,offset=crop(centers)
                        pix=locations(raster,np.ones_like(raster,bool),'centroid',cutoff)+offset
                        hit=matched_count(ref,pix,2.)
                        low=int((np.exp(-((centers-np.rint(centers))**2).sum(1)/8)<cutoff).sum())
                        exact=hit==len(ref)==len(pix)
                        totals+=[len(ref),hit,len(ref)-hit,len(pix)-hit,low,int(exact),1]
                        good &= exact
                        if i==0:
                            padded=np.full_like(frame,-1.)
                            padded[:len(centers)]=centers
                            full=heatmaps(torch.from_numpy(padded[None])).numpy()[0,0]
                            slot=(slice(offset[0],offset[0]+len(raster)),slice(offset[1],offset[1]+raster.shape[1]))
                            np.testing.assert_allclose(full[slot],raster,atol=2e-7,rtol=1e-6)
                            assert (full>=cutoff).sum()==(raster>=cutoff).sum()
                    entire+=int(good)
                results[f'{seed}_{coat}_{arm}_{int(rounded)}']=dict(cutoff=cutoff,totals=totals.tolist(),
                    perfect_layouts=entire,layouts=len(source))
    payload=dict(axes=['seed','paint','teaching_arm_matched_or_self','rounded'],
                 fields=['intended','matched','lost','extra','individual_peaks_below_cutoff','perfect_frames','frames'],
                 systems=results)
    (root/'training.json').write_text(json.dumps(payload,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();score(a.root)
