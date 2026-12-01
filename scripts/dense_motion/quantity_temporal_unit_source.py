"""Audit RGB-only single and double real change marks and the unsigned candidate ceiling."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter
from dense_motion.quantity_real_insert_source import read
from dense_motion.quantity_real_vote_exam import labels
from dense_motion.quantity_real_vote_set_source import patch
from dense_motion.quantity_scene_stock_data import groups
from dense_motion.quantity_temporal_real_units import residual


def audit(data,home):
    out=home/'quantity-region-votes'
    setups=groups(json.loads((home/'quantity-local-real-stock/source.json').read_text()),'train')
    target=json.loads(Path(__file__).with_name('real-vote-targets.json').read_text())
    rows=[]
    for g,name in enumerate(sorted(setups)):
        for vi,view in enumerate(('top','bottom')):
            paths=[data/p for p in setups[name][view]];images=[read(p).astype('i2') for p in paths];masks=[labels(p) for p in paths]
            ids=[int(np.setdiff1d(np.unique(b),np.unique(a)).item()) for a,b in zip(masks,masks[1:])]
            for d in (1,2):
                for k in range(11-d):
                    pts=[target['points'][g][vi][t][0] for t in range(k,k+d)]
                    lo,hi=images[k],images[k+d];accepted=True
                    if d==2:
                        middle=images[k+1];yy,xx=np.array(pts[0])*4
                        shift=np.median(hi-middle,axis=(0,1))
                        error=abs(patch(hi,yy,xx)-patch(middle,yy,xx)-shift).mean()
                        accepted=bool(error<=8 and abs(np.array(pts[0])-pts[1]).max()>1)
                    proposal=maximum_filter(residual(hi,lo),size=3)[::4,::4]>=12
                    gt=masks[k+d][2::20,2::20]
                    correct=all(int(gt[y,x])==i for (y,x),i in zip(pts,ids[k:k+d]))
                    allowed=all((proposal&(gt==i)).any() for i in ids[k:k+d])
                    rows.append(dict(group=name,g=g,view=view,k=k,d=d,accepted=accepted,correct=correct,
                                     reachable=allowed,open_fraction=float(proposal.mean()),points=pts))
    summary={}
    for view in ('top','bottom'):
        summary[view]={}
        for d in (1,2):
            rr=[r for r in rows if r['view']==view and r['d']==d]
            a=[r for r in rr if r['accepted']]
            summary[view][d]=dict(n=len(rr),accepted=len(a),correct=sum(r['correct'] for r in a),reachable=sum(r['reachable'] for r in rr),
                                  mean_open=np.mean([r['open_fraction'] for r in rr]))
    ok=all(r['accepted']>=.5*r['n'] and r['correct']>=.9*r['accepted'] and r['reachable']>=.95*r['n'] for v in summary.values() for r in v.values())
    (out/'temporal-source.json').write_text(json.dumps(dict(qualified=ok,summary=summary,rows=rows),separators=(',',':')))
    print(ok,summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('home',type=Path);a=p.parse_args();audit(a.data,a.home)
