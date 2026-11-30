"""Upper bounds and amount of RGB evidence when physical cap motion is shared."""
import argparse
import json
from pathlib import Path
import numpy as np
from dense_motion.three_cap_assembly import build
from dense_motion.common_motion_score import TOTALS,draws,describe

PAIRS=[(a,b) for a in range(4) for b in range(a+1,4) if TOTALS[a]!=TOTALS[b]]


def ceiling(images):
    # Dictionary equality includes an exact comparison of the bytes on hash collision.
    groups={}
    for im,n in zip(images,TOTALS,strict=True):
        groups.setdefault(im.tobytes(),[]).append(n)
    best=sum(np.bincount(xs).max() for xs in groups.values())
    return [best/4,int(best==4)]


def render(root,c):
    ids=np.load(root/f'cell-{c}.npz')['ids']
    cap=[];changed=[];peaks=[]
    for rank,i in enumerate(ids):
        cap_row=[];change_row=[];peak_row=[]
        for q,scale in enumerate((.85,1.15)):
            z=build(i,c,rank,scale=scale,matched=True,common_motion=True)
            ims=z['movies']
            if rank==0:
                np.testing.assert_array_equal(ims,np.load(root/f'example-{c}-{q}-1.npz')['movies'])
            cuts=((ims.astype(np.uint16)+8)//16).astype(np.uint8)
            cap_row.append([[ceiling(v[:,0]),ceiling(v)] for v in (ims,cuts)])
            pixel=[];maxima=[]
            for a,b in PAIRS:
                d=abs(ims[a].astype(np.int16)-ims[b]).max(-1)
                # Movie area is the union over time at image positions, not a sum of frame counts.
                ds=(d[0],d.max(0))
                pixel.append([[(view>t).sum() for t in (0,2,10)] for view in ds])
                maxima.append([view.max() for view in ds])
            change_row.append(pixel);peak_row.append(maxima)
        cap.append(cap_row);changed.append(change_row);peaks.append(peak_row)
    np.savez_compressed(root/f'pixels-{c}.npz',ids=ids,ceiling=cap,changed=changed,peak=peaks)


def aggregate(root):
    cells=[np.load(root/f'pixels-{c}.npz') for c in range(4)]
    d={k:np.concatenate([c[k] for c in cells]) for k in cells[0].files}
    assert len(set(d['ids']))==64
    r=draws(4,16,424693);out={}
    for q in (0,1):
        for mode in (0,1):
            stats={}
            for quant,name in enumerate(('exact','nearest16')):
                z=d['ceiling'][:,q,quant,mode]
                stats[name]=dict(direct=describe(z[:,0],r),all_worlds=describe(z[:,1],r))
            p=d['changed'][:,q,:,mode]
            stats['median_changed_pixels']=np.median(p,axis=(0,1)).tolist()
            stats['mean_changed_pixels']=[describe(p[:,:,k].mean(1),r) for k in range(3)]
            stats['indistinguishable_different_count_pairs']=int((p[:,:,0]==0).sum())
            stats['total_different_count_pairs']=int(np.prod(p.shape[:2]))
            stats['median_peak_channel_difference']=float(np.median(d['peak'][:,q,:,mode]))
            out[f'{q}_{mode}']=stats
    (root/'pixel-audit.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--camera',type=int)
    a=p.parse_args()
    if a.camera is None:aggregate(a.root)
    else:render(a.root,a.camera)
