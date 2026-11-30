"""Audit all physical cap-removal surfaces on the first draw before screening."""
from pathlib import Path
from collections import Counter
import argparse,json
import numpy as np
from dense_motion.local_contact import build_chain, settings, coatings, Reject


def inspect(root,panel,c,fold):
    slots=8 if panel==507 else 16
    for rank in range(fold,slots,2):
        ident=panel*1000000+c*200000+rank*1000;n=3+(rank//4+c)%2
        paint=settings(c+101,rank,n,panel!=507);coats=coatings(ident,c,rank,panel!=507)
        totals=np.zeros((2,4),int);shifts=[];rejects=Counter()
        for q,col in enumerate(coats):
            for target,sign in [(-1,1),*[(i,side) for i in range(n) for side in (-1,1)]]:
                try:
                    z=build_chain(ident,c,rank,(.85,1.15)[(rank//2+c)%2],True,n,
                                  graph=('bend','branch')[(rank+c)%2] if n==4 else None,
                                  contact=(target,sign),link_paint=col,paint_override=paint,track_evidence=True,
                                  require_cap_visibility=False)
                except Reject as e:
                    rejects[str(e)]+=1
                    continue
                masks=z['track_masks'];area=masks.sum((-1,-2));overlap=(masks.sum(2)>1).sum((-1,-2))
                for mode,ix in enumerate(([0,4],[1,2,3])):
                    totals[mode]+=[(area[:,ix]<12).sum(),area[:,ix].size,(overlap[:,ix]>0).sum(),overlap[:,ix].size]
                if target>=0:
                    seq=masks[-1,:,target]
                    if seq[0].any() and seq[2].any():
                        shifts.append(float(np.linalg.norm(np.argwhere(seq[0]).mean(0)-np.argwhere(seq[2]).mean(0))))
        data=dict(ident=ident,c=c,n=n,rank=rank,other_rejections=dict(rejects),counts=totals.tolist(),shifts=shifts,
                  eligible=not rejects and not totals[:,[0,2]].any())
        (root/f'{ident}.json').write_text(json.dumps(data)+'\n')
        print(c,rank,data['eligible'],flush=True)


def summarize(root,panel):
    files=sorted(root.glob(f'{panel}*.json'));assert len(files)==(32 if panel==507 else 64)
    rows=[json.loads(p.read_text()) for p in files];summary={}
    for n in (3,4):
        sub=[r for r in rows if r['n']==n]
        counts=np.sum([r['counts'] for r in sub],axis=0);dis=np.concatenate([r['shifts'] for r in sub])
        summary[str(n)]=dict(total=len(sub),eligible=sum(r['eligible'] for r in sub),
            first_reset_small=sum(r['counts'][0][0]>0 for r in sub),first_reset_overlap=sum(r['counts'][0][2]>0 for r in sub),
            moved_small=sum(r['counts'][1][0]>0 for r in sub),moved_overlap=sum(r['counts'][1][2]>0 for r in sub),
            other=sum(bool(r['other_rejections']) for r in sub),totals=counts.tolist(),
            travel_quantiles=np.quantile(dis,[.1,.5,.9]).tolist())
    (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--panel',type=int,required=True)
    p.add_argument('--cell',type=int);p.add_argument('--fold',type=int)
    a=p.parse_args();a.root.mkdir(exist_ok=True)
    if a.cell is None:summarize(a.root,a.panel)
    else:inspect(a.root,a.panel,a.cell,a.fold)
