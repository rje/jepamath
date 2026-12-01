"""Collect additional independent teaching layouts for an exposure-matched data-scale study."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from dense_motion.repaint_folded_teaching import stage
from dense_motion.repaint_forecast_pixels import collect as encode


def slots(path):
    with np.load(path) as data:
        keys=data['keys'];raw=data['raw'];visible=data['visible'];active=data['active']
        digest=hashlib.sha256(raw.tobytes()).hexdigest()
    counts=[]
    for s in (0,1):
        sel=keys[:,1]==s;meta=keys[sel];vis=visible[sel];lab=active[sel]
        lookup={tuple(m):i for i,m in enumerate(meta)}
        wrong=meta.copy();wrong[:,4]=(wrong[:,4]+1)%8
        idx=np.array([lookup[tuple(m)] for m in wrong], dtype=np.intp)
        good=np.isfinite(lab)&vis&vis[idx]
        counts.append(np.bincount(lab[good].astype(int),minlength=2).tolist())
    return dict(digest=digest,labels=counts)


def collect_one(root,new,c,k):
    stage(root,new,c,k)
    path=root/str(new)/f'{new*1000000+c*200000+k*1000}.pkl.gz'
    if path.exists():encode(root,new,path)


def run(root):
    home=root.parent;previous=home/'repaint-forecast-pixels'
    outcome=json.loads((previous/'training.json').read_text())
    assert not outcome['qualified']
    assert any((np.diff(np.asarray(b['complete'])[1,:,1][:,[0,3]],axis=1)>=4).all() for b in outcome['banks'].values())
    reports={};passed=True
    for old,new in ((612,630),(614,632)):
        (root/str(new)).mkdir(parents=True,exist_ok=True)
        with ProcessPoolExecutor(10) as pool:
            jobs=[pool.submit(collect_one,root,new,c,k) for c,k in np.ndindex(4,16)]
            for j in jobs:j.result()
        original={int(f.stem):slots(f) for f in sorted((previous/str(old)).glob('*.npz'))}
        fresh={};rejected={}
        for c,k in np.ndindex(4,16):
            ident=new*1000000+c*200000+k*1000
            f=root/str(new)/f'{ident}.npz'
            if f.exists():fresh[ident]=slots(f)
            else:rejected[ident]=(f.parent/f'{ident}.pkl.rejected').read_text()
        existing={x['digest'] for x in original.values()}
        hashes={x['digest'] for x in fresh.values()}
        unique=len(existing)==len(original) and len(hashes)==len(fresh) and not (existing&hashes)
        matched=[]
        for i,src in fresh.items():
            oi=i-(new-old)*1000000
            if oi not in original:continue
            if (np.sum(src['labels'],axis=1)>0).all() and (np.sum(original[oi]['labels'],axis=1)>0).all():
                matched.append([oi,i])
        both=np.array([[min(fresh[i]['labels'][s])>0 for s in (0,1)] for _,i in matched],bool).reshape(-1,2).sum(0)
        ok=len(fresh)>=48 and len(matched)>=42 and (both>=40).all() and unique
        passed &= bool(ok)
        reports[old]=dict(new_bank=new,attempted=64,verified=len(fresh),rejected=rejected,unique=unique,
            matched=matched,both_classes=both.tolist(),original=original,new=fresh,qualifies=bool(ok))
        (root/f'bank-{new}.json').write_text(json.dumps(reports[old],indent=2)+'\n')
    (root/'quality.json').write_text(json.dumps(dict(qualified=passed,banks=reports),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path)
    run(parser.parse_args().root)
