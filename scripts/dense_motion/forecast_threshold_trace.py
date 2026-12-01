"""Bound the whole-scene performance obtainable from existing pair-score orderings."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from dense_motion.constant_area_fit import PairReader
from dense_motion.rotation_before_release import rank


def trace_layout(scores,cutoff,truth,pairs):
    # For a true partition, exclude every between-group edge and keep enough
    # within-group edges to connect each group. This yields one threshold interval.
    turns,worlds,_=scores.shape
    lows=np.full((turns,worlds),-np.inf);highs=np.full((turns,worlds),np.inf)
    exact=[];labels=truth[:,pairs[:,0]]==truth[:,pairs[:,1]]
    for t,w in np.ndindex(turns,worlds):
        row=scores[t,w];y=labels[w]
        if np.any(~y):lows[t,w]=row[~y].max()
        for g in set(truth[w]):
            members=np.where(truth[w]==g)[0]
            if len(members)==1:continue
            within=(truth[w,pairs[:,0]]==g)&y
            nodes={int(i):int(i) for i in members}
            for k in np.flatnonzero(within)[np.argsort(row[within])[::-1]]:
                a,b=pairs[k]
                old,new=nodes[a],nodes[b]
                if old==new:continue
                nodes={i:(new if c==old else c) for i,c in nodes.items()}
                if len(set(nodes.values()))==1:
                    highs[t,w]=min(highs[t,w],row[k]);break
            assert len(set(nodes.values()))==1
        exact.append(lows[t,w]<=cutoff<highs[t,w])
    possible=np.array([np.all(exact), lows.max()<highs.min(),
                       np.all(lows.max(1)<highs.min(1)),np.all(lows<highs)])
    assert np.all(possible[:-1]<=possible[1:])
    metrics=[np.mean(exact),np.mean((scores>cutoff)==labels[None]),rank(-scores,truth,pairs)]
    return possible,np.array(metrics)


@torch.inference_mode()
def assess(home,panel):
    source=home/'expected-motion-groups';cutoff=json.loads((source/'quality.json').read_text())['cutoff']
    nets=[]
    for s in (0,1):
        h=PairReader();h.load_state_dict(torch.load(source/'results'/f'{s}-forecast.pt',weights_only=True,map_location='cpu'));nets.append(h.eval())
    cells={}
    for f in sorted((source/str(panel)).glob('*.npz')):
        with np.load(f) as d:x,mag,ref,pairs=[d[k] for k in ('x','magnitude','ref','pairs')]
        for a,head in enumerate(nets+[None]):
            sc=head(torch.from_numpy(x)).numpy() if head else -mag
            # The scalar rule accepts equality on its float32 input.
            boundary=0 if head else float(np.nextafter(np.float32(-cutoff),np.float32(-np.inf)))
            flags,m=trace_layout(sc,boundary,ref,pairs)
            cells.setdefault((a,ref.shape[1]),[]).append(np.r_[flags,m])
    result={}
    ordinary=json.loads((source/f'{panel}.json').read_text())
    for a in (0,1,2):
        all_vals=[]
        for n in (3,4):
            v=np.array(cells[a,n]);all_vals.extend(v)
            result[f'{a}_{n}']=dict(layouts=len(v),complete=v[:,:4].sum(0).tolist(),rates=v[:,4:].mean(0).tolist())
        v=np.array(all_vals);fixed=v[:,0].sum()
        assert fixed==ordinary['complete'][a if a<2 else 0][0 if a<2 else 3][2]
        result[f'{a}_all']=dict(layouts=len(v),complete=v[:,:4].sum(0).tolist(),rates=v[:,4:].mean(0).tolist())
    return dict(panel=panel,order=['fixed_cut','one_cut_per_layout','one_cut_per_turn','one_cut_per_clip'],
                rates=['group_correct_per_clip','pair_correct','same_pair_discrimination'],systems=result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);args=p.parse_args()
    with ProcessPoolExecutor(2) as pool:
        runs={n:pool.submit(assess,args.root.parent,n) for n in (509,511)}
        for n,f in runs.items():(args.root/f'{n}.json').write_text(json.dumps(f.result(),indent=2)+'\n')
