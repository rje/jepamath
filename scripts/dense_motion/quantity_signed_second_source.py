"""Check endpoint visibility of weak labels and the value of a genuine intermediate observation."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter
from dense_motion.quantity_temporal_real_units import residual


def check(home):
    out=home/'quantity-signed-frames'
    with np.load(out/'upload/signed-frames.npz') as f:
        rgb=f['scenes'];records=f['records'];marks=f['points']
        weak={}
        for v in (0,1):
            eligible=[j for j,(_,view,_,d) in enumerate(records) if view==v and d==2]
            events=[]
            for j in eligible:
                g,view,k,d=records[j]
                valid=maximum_filter(residual(rgb[g,v,k+d],rgb[g,v,k]),3)[::4,::4]>=12
                events.append(int((valid&marks[j]).sum()))
            weak[('top','bottom')[v]]=dict(total=171,accepted=len(events),both_visible=events.count(2),hits=sum(events))
    exam=json.loads((out/'exam.json').read_text())['development']['rows']
    rank=json.loads((out/'rank.json').read_text())['rows']
    fixed={(r['group'],r['k'],r['d']):r['models'] for r in exam};ranked={(r['group'],r['k'],r['d']):r['models'] for r in rank}
    results={}
    for view in ('top','bottom'):
        rows=[]
        for r in rank:
            g,k,d=r['group'],r['k'],r['d']
            if g.split('/')[2]!=view or d!=2:continue
            outcomes=[]
            for i in (0,2):
                measured=[]
                for bank in (fixed,ranked):
                    a,b=bank[g,k,1][i]['full'],bank[g,k+1,1][i]['full']
                    measured.extend([bank[g,k,2][i]['full'],a and b])
                outcomes.append(measured)
            rows.append(outcomes)
        results[view]=np.sum(rows,axis=0).tolist()
    ok=all(r['both_visible']>=.9*r['accepted'] for r in weak.values())
    (out/'second-source.json').write_text(json.dumps(dict(qualified=ok,weak=weak,intermediate=results,order=['direct','two observed intervals','direct, supplied count and sign','two intervals, supplied count and sign']),indent=2))
    print(ok,weak,results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);a=p.parse_args();check(a.home)
