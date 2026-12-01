"""Diagnose location ranking while supplying the number and direction of a physical change."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import label,maximum_filter
from dense_motion.quantity_signed_frame_exam import SignedReader,scores
from dense_motion.quantity_real_insert_source import read
from dense_motion.quantity_real_vote_exam import labels
from dense_motion.quantity_temporal_real_units import residual


def ranked(scores,valid,k):
    z=np.where(valid,scores,-np.inf)
    maxima=valid&(z==maximum_filter(z,size=3,mode='constant',cval=-np.inf))
    cc,n=label(maxima,np.ones((3,3)))
    pts=[tuple(np.argwhere(cc==i)[0]) for i in range(1,n+1)]
    pts.sort(key=lambda p:(-float(z[p]),*p))
    return [[int(y),int(x)] for y,x in pts[:k]]


@torch.inference_mode()
def run(data,home):
    torch.set_num_threads(1);out=home/'quantity-signed-frames';nets=[]
    for s in (0,1):
        for arm in ('aligned','shuffled'):
            net=SignedReader().eval();net.load_state_dict(torch.load(out/'results'/f'{s}-{arm}.pt',map_location='cpu',weights_only=True));nets.append(net)
    m=json.loads((home/'quantity-real-stock/verified-table-files.json').read_text());rows=[]
    for scene in m:
        if scene['split']!='validation':continue
        files=[data/p for p in scene['frames']];rgb=np.stack([read(p) for p in files]);masks=[labels(p) for p in files]
        present=[set(np.unique(z)) for z in masks]
        x=torch.tensor(rgb).permute(0,3,1,2).float()/255
        for d in (1,2):
            n=11-d
            support=np.stack([maximum_filter(residual(rgb[k+d],rgb[k]),3)[::4,::4]>=12 for k in range(n)])
            maps=[net(x[:n],x[d:],x[:1].expand_as(x[:n])).numpy() for net in nets]
            for k,valid in enumerate(support):
                gt=present[k+d]-present[k]
                grid=masks[k+d][2::20,2::20]
                reachable=sum((valid&(grid==g)).any() for g in gt)
                measurements=[]
                for f in maps:
                    pos,neg=f[k];ranking=ranked(pos,valid,int(valid.sum()));pts=ranking[:d]
                    r=scores([[1,y,xx] for y,xx in pts],present[k],present[k+d],masks[k],masks[k+d])
                    sign=bool(valid.any() and pos[valid].max()>neg[valid].max())
                    hits={int(grid[y,xx]) for y,xx in pts}
                    areas=[(masks[k+d]==g).sum() for g in sorted(gt)]
                    shortlist=gt&{int(grid[y,x]) for y,x in ranking[:4]}
                    retained=ranking[:1]
                    if d==2 and ranking:
                        first=int(grid[tuple(ranking[0])])
                        retained+=next(([pt] for pt in ranking[1:] if first not in gt or int(grid[tuple(pt)])!=first),[])
                    suppress=len(gt&{int(grid[y,x]) for y,x in retained})==d
                    measurements.append(dict(shortlist=len(shortlist)==d,suppress=suppress,full=r['full'],hits=r['hits'],sign=sign,pts=pts,
                                             smaller_hit=(int(sorted(gt)[int(np.argmin(areas))]) in hits) if d==2 else None,
                                             larger_hit=(int(sorted(gt)[1-int(np.argmin(areas))]) in hits) if d==2 else None))
                rows.append(dict(group=scene['group'],k=k,d=d,reachable=int(reachable),models=measurements))
    summary={}
    for v in ('top','bottom'):
        summary[v]={}
        for d in (1,2):
            rr=[r for r in rows if r['group'].split('/')[2]==v and r['d']==d]
            metrics=('full','hits','sign','suppress','shortlist')+(('smaller_hit','larger_hit') if d==2 else ())
            summary[v][d]=dict(n=len(rr),reachable=sum(r['reachable']==d for r in rr),
                               **{field:[sum(r['models'][i][field] for r in rr) for i in range(4)] for field in metrics})
    ok=all(r['full'][s]>=.9*r['n'] for v in summary.values() for r in v.values() for s in (0,2))
    (out/'rank.json').write_text(json.dumps(dict(summary=summary,qualified=ok,rows=rows),separators=(',',':')))
    print(ok,summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('home',type=Path);a=p.parse_args();run(a.data,a.home)
