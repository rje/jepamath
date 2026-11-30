"""Upper bound on counting from exactly identical five-view films on panel 497."""
import argparse
import gzip
import hashlib
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from dense_motion.motion_evidence_held import film, settings, coatings


def audit(root):
    files=sorted(root.glob('497*.pkl.gz'))
    assert len(files)==64
    rows=[]
    for p in files:
        ident=int(p.name.split('.')[0])
        c,rem=divmod(ident-497000000,200000)
        rank=rem//1000
        n=3+(rank//4+c)%2
        paint=settings(c+101,rank,n,True)
        with gzip.open(p,'rb') as f:
            records=pickle.load(f)
        for r in range(3):
            for q,coat in enumerate(coatings(ident,c,rank,True)):
                truths={w:len(set(tr)) if (tr>=0).all() else -1 for regime,co,s,d,w,*_,tr in records if (regime,co,s,d)==(r,q,0,0)}
                frames=film(ident,c,rank,n,paint,coat,regime=r)['movies']
                bins=defaultdict(list)
                for w,clip in enumerate(frames):
                    bins[hashlib.sha256(clip.tobytes()).digest()].append(w)
                multiple=False
                correct=0
                missing=0
                for worlds in bins.values():
                    assert all(np.array_equal(frames[w],frames[worlds[0]]) for w in worlds)
                    counts=Counter(truths[w] for w in worlds)
                    missing+=counts.pop(-1,0)
                    multiple |= len(counts)>1
                    if counts:
                        correct+=max(counts.values())
                rows.append([ident,r,q,len(frames),len(bins),missing,int(multiple),correct])
    a=np.array(rows)
    metrics={}
    for r,q in np.ndindex(3,2):
        b=a[(a[:,1]==r)&(a[:,2]==q)]
        metrics[f'{r}_{q}']=dict(layouts=len(b),verified=int((b[:,3]-b[:,5]).sum()),
            unknown=int(b[:,5].sum()),impossible_layouts=int(b[:,6].sum()),mean_count_ceiling=float((b[:,7]/(b[:,3]-b[:,5])).mean()))
    np.savez_compressed(root/'collision-layouts.npz',rows=a)
    (root/'collisions.json').write_text(json.dumps(metrics,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    audit(p.parse_args().root)
