"""Find all cutoffs which yield exactly the observed physical groups across an entire layout."""
import argparse
import json
from pathlib import Path
import numpy as np
from dense_motion.assembly_score import components
from dense_motion.connector_coat_score import system, scores


def errors(parts, r):
    anchor, truth = r['anchor'], r['truth']
    if np.any(anchor < 0) or np.any(truth < 0):
        return True, False, False
    hits = (parts[anchor, None] == parts) @ r['ov'] >= .5*r['area']
    want = truth[:, None] == truth
    return False, bool((want & ~hits).any()), bool((~want & hits).any())


def interval(r, prob):
    n = len(r['ov'])
    fixed = errors(components(n, r['pair'][prob < .5])[1], r)
    levels = np.unique(prob)
    intervals = []
    for i, lower in enumerate(np.r_[-np.inf, levels]):
        upper = levels[i] if i < len(levels) else np.inf
        parts = components(n, r['pair'][prob <= lower])[1]
        if not any(errors(parts, r)):
            intervals.append((lower, upper))
    if not intervals:
        return fixed, (np.inf, -np.inf)
    assert all(a[1] == b[0] for a, b in zip(intervals, intervals[1:]))
    return fixed, (intervals[0][0], intervals[-1][1])


def run(root,s):
    files=sorted(root.glob('487*.npz'));assert len(files)==64
    net=system(root,s,'varied');result={}
    for q,arm in np.ndindex(2,2):
        reasons=[];bounds=[];physical=[]
        for file in files:
            with np.load(file) as z:
                pre=f'{s}_{q}_{arm}_'
                keys=sorted(k[:-4] for k in z.files if k.startswith(pre) and k.endswith('_rgb'))
                rows=[{k:z[key+'_'+k] for k in ('rgb','pair','ov','area','truth','anchor','y')} for key in keys]
                raw=np.concatenate([r['rgb'] for r in rows])
                probs=scores(net,raw,'full') if len(raw) else np.empty(0)
                offset=0;lo,hi=-np.inf,np.inf;fails=[];oracle=[]
                for r in rows:
                    end=offset+len(r['pair'])
                    failed,(low,high)=interval(r,probs[offset:end]);offset=end
                    lo=max(lo,low);hi=min(hi,high)
                    fails.append(failed)
                    oracle.append(not any(errors(components(len(r['ov']),r['pair'][r['y']==0])[1],r)))
                bounds.append((lo,hi));reasons.append(np.any(fails,0));physical.append(all(oracle))
        b=np.array(bounds);e=np.array(reasons);eligible=np.array(physical)
        thresholds=np.unique(np.r_[0.,.5,np.nextafter(1.,2.),b[np.isfinite(b)]])
        fixed=(b[:,0]<.5)&(.5<=b[:,1]);assert np.array_equal(fixed,~e.any(1))
        valid=(b[:,0,None]<thresholds)&(thresholds<=b[:,1,None])
        for mask,label in [(np.ones(64,bool),'all'),(eligible,'removal_solvable')]:
            result[f'{q}_{arm}_{label}']=dict(layouts=int(mask.sum()),fixed=int(fixed[mask].sum()),
                best_shared=int(valid[mask].sum(0).max()),per_layout=int((b[mask,0]<b[mask,1]).sum()),
                query_missing=int(e[mask,0].sum()),group_member_missing=int(e[mask,1].sum()),extra_member=int(e[mask,2].sum()),
                missing_only=int((~e[mask,0]&e[mask,1]&~e[mask,2]).sum()),extra_only=int((~e[mask,0]&~e[mask,1]&e[mask,2]).sum()))
    (root/f'ranking-{s}.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('seed',type=int);a=p.parse_args();run(a.root,a.seed)
