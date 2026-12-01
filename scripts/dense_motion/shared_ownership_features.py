"""Pair evidence in the reference pose and four tracked RGB observations."""
import numpy as np

LONG, CROSS = np.meshgrid(np.linspace(-.55,.55,7), [-.12,0.,.12])
WIDTH = 8 + 3*LONG.size


def frame_evidence(frame, empty, keep, points, pairs):
    from scipy.ndimage import label, map_coordinates
    out = np.zeros((len(pairs), WIDTH),np.float32)
    if not len(pairs):
        return out
    delta = frame.astype(np.int16)-empty.astype(np.int16)
    ids,_ = label((np.abs(delta).max(-1)>10)&keep,np.ones((3,3)))
    area = np.bincount(ids.ravel()); area[0]=0
    pos = points[pairs]
    yr,xr = np.rint(pos).astype(int).transpose(2,0,1)
    lobes = ids[yr,xr]
    sizes = np.sort(np.log1p(area[lobes])/8,axis=1)
    color = np.sort(np.linalg.norm(delta[yr,xr].astype(float),axis=-1)/441.7,axis=1)
    vector = pos[:,1]-pos[:,0]; length=np.linalg.norm(vector,axis=-1)
    out[:,:8]=np.column_stack((np.ones(len(pairs)),length/64,
                  (lobes[:,0]>0)&(lobes[:,0]==lobes[:,1]),sizes,color,(lobes>0).all(1)))
    normal=vector[:,::-1]*[-1,1]
    coords=pos.mean(1)[:,None,None,:]+LONG[None,:,:,None]*vector[:,None,None,:]+CROSS[None,:,:,None]*normal[:,None,None,:]
    for ch in range(3):
        raw=map_coordinates(delta[:,:,ch].astype('f'),coords.reshape(-1,2).T,order=1,mode='nearest').reshape(len(pairs),*LONG.shape)
        # A 180 degree turn exchanges the two region indices. The representation is invariant to that choice.
        out[:,8+ch*LONG.size:8+(ch+1)*LONG.size]=((raw+raw[:,::-1,::-1])/(2*255)).reshape(len(pairs),-1)
    return out


def features(clip,empty,keep,centers):
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    n=len(centers[0]);pairs=np.transpose(np.triu_indices(n,1))
    rows=np.zeros((len(pairs),len(clip),WIDTH),np.float32)
    order=np.arange(n)
    for t,(frame,pos) in enumerate(zip(clip,centers,strict=True)):
        if t:
            old=np.flatnonzero(order>=0);new_order=np.full(n,-1,int)
            if len(old) and len(pos):
                a,b=linear_sum_assignment(cdist(centers[t-1][order[old]],pos,'sqeuclidean'))
                new_order[old[a]]=b
            order=new_order
        ok=(order[pairs]>=0).all(1)
        rows[ok,t]=frame_evidence(frame,empty,keep,pos,order[pairs[ok]])
    return pairs,rows
