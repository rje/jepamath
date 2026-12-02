"""Pool predicted visual-part votes in continuous coordinates without a supplied count."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree


def pool_votes(endpoints, weights, radius=1.25, minimum_mass=.45):
    if not len(endpoints):
        return []
    n=len(endpoints)
    pairs=cKDTree(endpoints).query_pairs(radius,output_type='ndarray')
    diagonal=np.arange(n)
    rows=np.r_[diagonal,pairs[:,0],pairs[:,1]]
    cols=np.r_[diagonal,pairs[:,1],pairs[:,0]]
    neighbors=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,n)).tocsr()
    live=np.ones(n,dtype=bool)
    result=[]
    while live.any():
        mass=np.where(live,neighbors.dot(weights*live),-1)
        winner=int(np.argmax(mass))
        if mass[winner]<minimum_mass:
            break
        ids=neighbors.indices[neighbors.indptr[winner]:neighbors.indptr[winner+1]]
        active=ids[live[ids]]
        result.append(np.average(endpoints[active],axis=0,weights=weights[active]).tolist())
        live[active]=False
    return result


def read_votes(field, use_motion=True):
    ys,xs=np.nonzero(field[0]>=0)
    sources=np.stack([ys,xs],axis=1).astype(np.float64)
    end=sources+8*field[1:3,ys,xs].T if use_motion else sources
    weights=np.exp(np.clip(field[3,ys,xs].astype(np.float64),-np.log(3072),0))
    # The reader coordinate convention is the center of each 2-by-2 input cell.
    return [[2*y+.5,2*x+.5] for y,x in pool_votes(end,weights)]
