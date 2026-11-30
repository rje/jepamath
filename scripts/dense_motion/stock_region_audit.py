"""Locate observed cap footprints in the connected components responsible for impossible stock counts."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import binary_dilation
from scipy.spatial.distance import pdist,squareform,cdist
from dense_motion.direct_stock_transfer import model,window,locations,changed_masks,components,PAINTS
from dense_motion.mixed_paint_lesson_data import stock,BLUE,HELD
from dense_motion.repaint_center_data import center


def graph(ms):
    if not len(ms):return 0,np.array([],int),np.empty((0,2),int)
    pos=np.array([np.argwhere(m).mean(0) for m in ms]);ii,jj=np.triu_indices(len(pos),k=1)
    take=squareform(pdist(pos))[ii,jj]<=16
    edges=np.column_stack((ii[take],jj[take]))
    low,labels=components(len(ms),edges)
    return low,labels,edges


@torch.inference_mode()
def collect(root,c):
    home=root.parent
    source=home/'direction-balanced-stocks/memory'/f'cell-{c}'
    old=np.load(home/'stock-feasible-counts'/f'{c}.npz')['rows']
    old=old[old[:,5]!=old[:,8]]
    cuts=json.loads((home/'center-readout-481/thresholds.json').read_text())
    nets=[]
    for s in (0,1):
        mark=model().eval();mark.load_state_dict(torch.load(home/'repaint-centers/results'/f'{s}-varied-2000.pt',map_location='cpu',weights_only=True))
        nets.append((mark,cuts[str(s)]['centroid']['threshold']))
    ids=json.loads((source/'manifest.json').read_text())['ids'];palette=np.c_[HELD[[0,2]],np.ones(2)]
    rows=[];saved=False
    for rank,ident in enumerate(ids):
        ix=np.zeros(3,int);ix[(rank+c)%3]=1
        with np.load(source/f'{ident}.npz') as film:
            for q,paint in enumerate((None,BLUE,palette[ix],palette[1-ix])):
                select=old[(old[:,0]==ident)&(old[:,2]==q)]
                if not len(select):continue
                z=stock(ident,c,rank,paint_override=paint,endpoint_masks=True)
                np.testing.assert_array_equal(z['movies'],film[PAINTS[q]])
                masks=z['endpoint_masks'].reshape(8,2,3,128,128);movies=z['movies'].reshape(8,5,128,128,3)
                keep=window(z)
                for _,s,_,d,v,y,expected_low,expected_n,_ in select:
                    frame=movies[v,4*d]
                    net,cut=nets[s];heat=net(torch.from_numpy(frame[None]))[0,0].sigmoid().numpy()
                    centers=locations(heat,keep,'centroid',cut)
                    ms=changed_masks(frame,z['empty'],keep,centers)
                    low,labels,edges=graph(ms);n=len(ms)
                    assert (low,n)==(expected_low,expected_n)
                    caps=masks[v,d]
                    if not caps.any((1,2)).all():
                        raise ValueError(('invisible physical cap',ident,s,q,d,v))
                    pts=np.array([center(m) for m in caps])
                    ys,xs=pts.T
                    membership=ms[:,ys,xs]
                    real=membership.any(1);missing=int((~membership.any(0)).sum())
                    no_cap=[j for j in range(low) if not real[labels==j].any()]
                    zone=binary_dilation((abs(movies[v].astype(np.int16)-z['closed']).max(-1)>10).any(0),np.ones((3,3),bool),iterations=2)
                    inside=sum((ms[labels==j].any(0)&zone).any() for j in no_cap)
                    pixels=np.argwhere((abs(frame.astype(np.int16)-z['empty']).max(-1)>10)&keep)
                    snapped=np.empty((0,2),int)
                    if len(pixels) and len(centers):
                        distances=cdist(centers,pixels)
                        snapped=pixels[distances.argmin(1)[distances.min(1)<=2]]
                    ys0,xs0=snapped.T
                    center_inside=sum(bool((ms[labels==j].any(0)[ys0,xs0]&zone[ys0,xs0]).any()) for j in no_cap)
                    filtered=ms[real];qlow=graph(filtered)[0];plow=graph(caps)[0]
                    rows.append([ident,s,q,d,v,y,n,low,len(no_cap),inside,missing,int((~real).sum()),qlow,len(filtered),plow,center_inside])
                    if not saved and q and low>y and no_cap:
                        np.savez_compressed(root/f'example-{c}.npz',movie=frame,cap=pts,regions=ms,edges=edges,labels=labels,unanchored=no_cap,zone=zone,
                                            key=[ident,s,q,d,v],expected=y,low=low)
                        saved=True
        print(c,rank,ident,len(rows),flush=True)
    assert len(rows)==len(old)
    np.savez_compressed(root/f'{c}.npz',rows=np.asarray(rows,int))


def score(root):
    a=np.concatenate([np.load(root/f'{c}.npz')['rows'] for c in range(4)]);out={}
    for s,q in np.ndindex(2,4):
        b=a[(a[:,1]==s)&(a[:,2]==q)]
        kept=(b[:,12]<=b[:,5])&(b[:,5]<=b[:,13]);phys=b[:,14]<=b[:,5]
        out[f'{s}_{q}']=dict(visits=len(b),excess_components=int((b[:,7]>b[:,5]).sum()),too_few_regions=int((b[:,6]<b[:,5]).sum()),
                            component_without_cap=int((b[:,8]>0).sum()),unanchored_components=int(b[:,8].sum()),component_touches_opening=int(b[:,9].sum()),marker_within_opening=int(b[:,15].sum()),
                            any_missing_query=int((b[:,10]>0).sum()),restored_filter=int(kept.sum()),restored_physical=int(phys.sum()))
    (root/'final.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);a=p.parse_args()
    if a.cell is None:score(a.root)
    else:collect(a.root,a.cell)
