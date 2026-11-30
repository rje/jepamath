"""Image-plane pair-direction change across two ordinary, oppositely turning films."""
import numpy as np


def transverse_features(current,other,i,j):
    """Use the common observed starting positions to order the matched endpoints."""
    result=np.zeros((len(current['pos']),12),np.float32)
    if not len(i):return result
    swapped=np.max(abs(current['pos'][i]-other['pos'][j,::-1]),axis=(1,2))<.0001
    valid=current['ok'][i]&other['ok'][j]
    for field,offset in [('native_xy',0),('refined_xy',4)]:
        a=current[field][i];b=other[field][j].copy();b[swapped]=b[swapped,:,::-1]
        paired=.5*((a[:,:,1]-a[:,:,0])+(b[:,:,1]-b[:,:,0]))
        start=paired[:,0];norm=np.linalg.norm(start,axis=1)
        normal=start[:,[1,0]]*[-1,1]/np.maximum(norm[:,None],1e-6)
        shift=np.abs(np.einsum('ntd,nd->nt',paired-start[:,None],normal))
        use=valid[:,1:]&(norm[:,None]>1e-6)
        result[i,offset:offset+4]=np.where(use,shift[:,1:],0)
    result[i,8:]=valid[:,1:]
    assert np.isfinite(result).all()
    return result
