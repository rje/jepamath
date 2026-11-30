"""Cross three input blocks between verified weak/full twins with the same initial proposals."""
import argparse,gzip,json,pickle
from itertools import permutations
from pathlib import Path
import numpy as np
import torch
from dense_motion.gap_variation_fit import GapReader
from dense_motion.gap_variation_held import load,components,label_graph,bounds


@torch.inference_mode()
def trace(root):
    home=root.parent;bank=home/'gap-variation-500'
    files=sorted(bank.glob('500*.pkl.gz'));assert len(files)==64
    nets=[load(GapReader(True),home/'gap-variation-fit/results'/f'{s}-variation-8000.pt') for s in (0,1)]
    data={};signals={}
    for file in files:
        with gzip.open(file,'rb') as f:records={tuple(a[:5]):a for a in pickle.load(f) if a[3]==0 and a[0] in (1,2)}
        per={}
        for key,weak in records.items():
            r,q,s,d,w=key
            if r!=1:continue
            full=records[2,q,s,d,w]
            assert weak[5]==full[5]
            for i in (6,8,9,10,11,12):np.testing.assert_array_equal(weak[i],full[i])
            k,pair,_,y,anchor,ov,area,tr,old,app=weak[5:]
            new,pfull=full[-2:]
            for mode in range(9):
                use=7 if mode==8 else mode
                feat=np.concatenate([(new if use&(1<<j) else old)[:,col] for j,col in enumerate((slice(0,48),slice(48,96),slice(96,100)))],axis=1)
                veto=nets[s](torch.from_numpy(feat)).numpy()>=0
                join=((pfull if mode==8 else app)<.5)&~veto
                count=components(k,pair[join])[0]
                hit=(tr>=0).all() and count==len(set(tr)) and label_graph(k,pair,join,anchor,ov,area,tr)
                per.setdefault((s,q,mode),[]).append(hit)
                if mode in (0,8):
                    st=signals.setdefault(f'{s}_{q}_{mode}',np.zeros(4,int))
                    st+=np.array([(y==1).sum(),((y==1)&veto).sum(),(y==0).sum(),((y==0)&veto).sum()])
        for k,v in per.items():data.setdefault(k,[]).append(all(v))
    prev=json.loads((bank/'final.json').read_text())['systems'];systems={};effects={}
    boot=np.random.default_rng(500872).integers(64,size=(10000,64))
    for s,q in np.ndindex(2,2):
        a=np.array([data[s,q,m] for m in range(9)],float)
        for r,m in ((1,0),(2,8)):assert a[m].mean()==prev[f'{s}_{r}_{q}_4']['forward'][0]
        at=np.zeros((3,64))
        for order in permutations(range(3)):
            cur=0
            for block in order:
                nxt=cur|(1<<block);at[block]+=(a[nxt]-a[cur])/6;cur=nxt
        np.testing.assert_allclose(at.sum(0),a[7]-a[0],atol=1e-12)
        for i in range(9):systems[f'{s}_{q}_{i}']=bounds(a[i],boot)
        for i in range(3):effects[f'{s}_{q}_{i}']=bounds(at[i],boot)
        effects[f'{s}_{q}_head']=bounds(a[7]-a[0],boot)
        effects[f'{s}_{q}_appearance']=bounds(a[8]-a[7],boot)
    (root/'final.json').write_text(json.dumps(dict(systems=systems,effects=effects,signals={k:v.tolist() for k,v in signals.items()},
        signal_fields=['separate','vetoed_separate','same','vetoed_same']),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);trace(p.parse_args().root)
