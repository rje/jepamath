"""Test count and exact membership on every configuration, with controls frozen before scoring."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from dense_motion.constant_area_fit import ARMS,PairReader
from dense_motion.two_weak_probes import components


@torch.inference_mode()
def assess(root,panel):
    heads={}
    for s in (0,1):
        for a in ARMS:
            net=PairReader()
            net.load_state_dict(torch.load(root/'results'/f'{s}-{a}.pt',map_location='cpu',weights_only=True))
            heads[s,a]=net.eval()
    threshold=json.loads((root/'quality.json').read_text())['threshold']
    folder=root/f'films-{panel}';files=sorted(folder.glob('*.npz'));rejected=sorted(folder.glob('*.rejected'))
    if panel==534:
        training=set()
        for src in (509,511):
            for f in (root/f'films-{src}').glob('*.npz'):
                with np.load(f) as z:training.add(str(z['start']))
    n=64 if panel==534 else 96;assert len(files)+len(rejected)==n
    all_flags=np.zeros((n,2,4,2),int);intermediate={};freq={};hashes=set();frames=swaps=0
    for i,path in enumerate(files):
        with np.load(path) as d:
            x=torch.from_numpy(d['x']);dc=torch.from_numpy(d['distance']);truth=d['ref'];pairs=d['pairs'];score=d['score']
            key=str(d['start']);assert key not in hashes
            if panel==534:assert key not in training
            hashes.add(key);frames+=int(d['frames']);swaps+=int(d['swaps'])
        match=truth[:,:,None]==truth[:,None,:];count=np.array([len(set(t)) for t in truth])
        for s in (0,1):
            maps=[heads[s,a](dc if a=='distance' else x).numpy()>0 for a in ARMS]+[score<=threshold]
            for j,joins in enumerate(maps):
                by_count=[];by_members=[]
                for w,edge in enumerate(joins):
                    k,g=components(truth.shape[1],pairs[edge]);by_count.append(k==count[w])
                    by_members.append(np.array_equal(g[:,None]==g[None,:],match[w]))
                by_count=np.array(by_count);by_members=np.array(by_members)
                all_flags[i,s,j]=[by_count.all(),by_members.all()]
                for k in sorted(set(count)):
                    sel=count==k
                    fkey=f'{s}_{j}_{truth.shape[1]}_{k}'
                    freq.setdefault(fkey,[]).append([by_count[sel].mean(),by_members[sel].mean()])
                    if 1<k<truth.shape[1]:
                        intermediate.setdefault(fkey,[]).append([by_count[sel].all(),by_members[sel].all()])
    bootstrap=np.random.default_rng(panel).integers(n,size=(10000,n));stats={}
    qualifies=len(files)>=(61 if panel==534 else 90)
    for s in (0,1):
        arr=all_flags[:,s,:,1];d=dict(count=all_flags[:,s,:,0].sum(0).tolist(),complete=arr.sum(0).tolist())
        for j,name in ((1,'distance'),(2,'shifted'),(3,'threshold')):
            diff=arr[:,0]-arr[:,j]
            d['vs_'+name]=[int(diff.sum()),*np.quantile(diff[bootstrap].sum(1),[.025,.975]).tolist()]
        qualifies &= d['complete'][0]>=int(.75*n) and d['vs_distance'][0]>=6 and d['vs_shifted'][0]>=10 and min(d['vs_distance'][1],d['vs_shifted'][1])>0
        stats[s]=d
    np.savez_compressed(root/f'scored-{panel}.npz',ids=[int(f.stem) for f in files+rejected],correct=all_flags)
    return dict(panel=panel,verified=len(files),attempts=n,rejected=[f.stem for f in rejected],track_swaps=swaps,
                frames=frames,order=(*ARMS,'threshold'),systems=stats,qualifies=bool(qualifies),
                per_count={k:np.mean(v,axis=0).tolist() for k,v in freq.items()},
                all_at_equal_count={k:[len(v),*np.sum(v,axis=0).astype(int).tolist()] for k,v in intermediate.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('panel',type=int,choices=(509,511,534));a=p.parse_args()
    (a.root/f'{a.panel}-score.json').write_text(json.dumps(assess(a.root,a.panel),indent=2)+'\n')
