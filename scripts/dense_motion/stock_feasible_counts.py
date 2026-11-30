"""Test whether the observed region graph can represent the true numerical count at every visit."""
import argparse,json
from pathlib import Path
import numpy as np
from dense_motion.direct_stock_transfer import PAINTS,components,memory_score


def collect(root,c):
    source=root.parent/'direct-stock-transfer'
    files=sorted(source.glob(f'470{2*c}*.npz'))
    assert len(files)==16
    out={};detail=[]
    for file in files:
        with np.load(file) as z:
            for q,color in enumerate(PAINTS):
                xy=np.stack([z[f'xy_{q}_{v}'] for v in range(8)])
                for d in (0,1):
                    counts=[];regions=[]
                    for s in (0,1):
                        hit=[];ns=[]
                        for v,y in enumerate((1,2,2,3)*2):
                            key=f'{s}_{q}_{d}_{v}_'
                            n=int(z[key+'k']);low=components(n,z[key+'pair'])[0];pred=int(np.clip(y,low,n));ns.append(n);hit.append(pred)
                            detail.append([int(file.stem),s,q,d,v,y,low,n,pred])
                        counts.append(hit);regions.append(ns)
                    out.setdefault((color,d),[]).append((counts,[xy,xy],regions))
    ids=[int(f.stem) for f in files]
    for (color,d),v in out.items():
        dest=root/f'{color}-{d}';dest.mkdir(exist_ok=True)
        np.savez_compressed(dest/f'cell-{c}.npz',ids=ids,counts=[r[0] for r in v],locations=[r[1] for r in v],native=[r[2] for r in v])
    np.savez_compressed(root/f'{c}.npz',rows=detail)


def summarize(root):
    rows=np.concatenate([np.load(root/f'{c}.npz')['rows'] for c in range(4)]);out={}
    for q,color in enumerate(PAINTS):
        for d in (0,1):
            dest=root/f'{color}-{d}';memory_score(dest,470,root.parent)
            mem=json.loads((dest/'summary.json').read_text())
            for s in (0,1):
                v=rows[(rows[:,1]==s)&(rows[:,2]==q)&(rows[:,3]==d)]
                ids=np.unique(v[:,0]);assert len(ids)==64
                ok=v[:,5]==v[:,8]
                out[f'{color}_{d}_{s}']=dict(exact_visits=int(ok.sum()),total_visits=len(v),
                    all_eight=sum(bool(ok[v[:,0]==i].all()) for i in ids),
                    too_few_regions=int((v[:,7]<v[:,5]).sum()),too_many_components=int((v[:,6]>v[:,5]).sum()),
                    wrong_region_count=int((v[:,7]!=3).sum()),closest_count_memory_gates=sum(mem['gates'][f'{k}_{s}_{y}'] for k in (0,1) for y in (1,2,3)))
    (root/'final.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);a=p.parse_args()
    if a.cell is None:summarize(a.root)
    else:collect(a.root,a.cell)
