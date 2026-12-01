"""Fit one absolute grouping threshold in training; validate intact layouts separately."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from dense_motion.constant_area_fit import PairReader
from dense_motion.early_motion_strength import scene
from dense_motion.forecast_threshold_trace import trace_layout


def interval(magnitude,truth,pairs):
    lo,hi=0.,np.inf
    for t,w in np.ndindex(magnitude.shape[:2]):
        dist=magnitude[t,w];ref=truth[w]
        separate=ref[pairs[:,0]]!=ref[pairs[:,1]]
        if separate.any():hi=min(hi,float(dist[separate].min()))
        for group in np.unique(ref):
            members=np.flatnonzero(ref==group)
            if len(members)==1:continue
            owner={k:k for k in members}
            for j in np.argsort(dist):
                a,b=pairs[j]
                if a not in owner or b not in owner or owner[a]==owner[b]:continue
                old,new=owner[a],owner[b]
                owner={k:(new if v==old else v) for k,v in owner.items()}
                if len(set(owner.values()))==1:
                    lo=max(lo,float(dist[j]));break
            assert len(set(owner.values()))==1
    return lo,hi


def solve(ranges,cut):
    return int(((ranges[:,0]<=cut)&(cut<ranges[:,1])).sum())


def fit(ranges):
    cuts=np.unique(np.r_[0.,ranges[:,0]])
    cuts=cuts[np.isfinite(cuts)]
    scores=[solve(ranges,cut) for cut in cuts]
    return float(cuts[np.argmax(scores)])


def training(root):
    home=root.parent
    data={};out={}
    for panel in (509,511):
        pair=np.full((96,2,2),[np.inf,-np.inf])
        for i in range(96):
            c,k=divmod(i,24);name=f'{panel*1000000+c*200000+k*1000}.npz'
            paths=[home/folder/str(panel)/name for folder in ('expected-motion-groups','early-motion-strength')]
            if not all(p.is_file() for p in paths):continue
            for a,p in enumerate(paths):
                with np.load(p) as d:pair[i,a]=interval(d['magnitude'],d['ref'],d['pairs'])
        data[panel]=pair
        ref=json.loads((home/'early-motion-strength'/f'{panel}.json').read_text())['systems']['fixed_residual']['complete']
        cut=float(np.float32(json.loads((home/'expected-motion-groups/quality.json').read_text())['cutoff']))
        for a in (0,1):
            assert solve(pair[:,a],cut)==ref[a][0]
            assert int((pair[:,a,0]<pair[:,a,1]).sum())==ref[a][1]
    for a,name in enumerate(('weak','strong')):
        r1,r2=data[509][:,a],data[511][:,a];ca,cb=fit(r1),fit(r2)
        pooled=fit(np.concatenate([r1,r2]));out[name]=dict(bank_cuts=[ca,cb],opposite_bank=[solve(r2,ca),solve(r1,cb)],
           own_bank=[solve(r1,ca),solve(r2,cb)],pooled_cut=pooled,pooled_on_each=[solve(r1,pooled),solve(r2,pooled)])
    out['scalar_qualifies']=min(out['strong']['opposite_bank'])>=72
    (root/'calibration.json').write_text(json.dumps(out,indent=2)+'\n')


def collect(root):
    # Only a prespecified teaching qualification can release these new movies.
    cal=json.loads((root/'calibration.json').read_text())
    assert json.loads((root.parent/'early-motion-strength/552.json').read_text())['qualifies']
    assert cal['scalar_qualifies'] or neural_ready(root)
    records=[]
    with ProcessPoolExecutor(8) as pool:
        futures=[pool.submit(scene,root,556,c,k,preserve_weak=True) for c in range(4) for k in range(16)]
        for f in futures:records.append(f.result())
    rejects=[v for v in records if 'rejected' in v]
    (root/'quality.json').write_text(json.dumps(dict(verified=len(records)-len(rejects),swaps=sum(v.get('swaps',0) for v in records),
                                                    rejected=rejects),indent=2)+'\n')


def neural_ready(root):
    folder=root.parent/'strength-curriculum'
    files=[folder/f'{p}-strong.json' for p in (509,511)]
    return all(p.is_file() for p in files) and all(min(row[1] for row in json.loads(p.read_text())['complete'])>=72 for p in files)


def lower_wilson(k,n):
    z=1.959963984540054;v=k/n
    return (v+z*z/(2*n)-z*np.sqrt((v*(1-v)+z*z/(4*n))/n))/(1+z*z/n)


@torch.inference_mode()
def score(root):
    cal=json.loads((root/'calibration.json').read_text());q=json.loads((root/'quality.json').read_text())
    heads=[]
    if neural_ready(root):
        for s in (0,1):
            h=PairReader();h.load_state_dict(torch.load(root.parent/'strength-curriculum/results'/f'{s}-strong_only.pt',weights_only=True,map_location='cpu'));heads.append(h.eval())
    counts={k:[0,0] for k in ['strong_cut','weak_cut','previous_cut',*[f'strong_reader_{s}' for s in range(len(heads))]]}
    cuts=[cal['strong']['pooled_cut'],cal['weak']['pooled_cut'],float(np.float32(1.55))]
    files=list((root/'556').glob('*.npz'));assert len(files)==q['verified']
    for path in files:
        with np.load(path) as d:
            ref,pairs=d['ref'],d['pairs']
            for a,(features,mags) in enumerate((('weak_x','weak_magnitude'),('x','magnitude'))):
                bounds=interval(d[mags],ref,pairs)
                for k,cut in zip(('strong_cut','weak_cut','previous_cut'),cuts):
                    counts[k][a]+=int(bounds[0]<=cut<bounds[1])
                for s,h in enumerate(heads):
                    logits=h(torch.from_numpy(d[features])).numpy()
                    counts[f'strong_reader_{s}'][a]+=int(trace_layout(logits,0.,ref,pairs)[0][0])
    limits={k:float(lower_wilson(v[1],64)) for k,v in counts.items()}
    valid=q['verified']>=61 and q['swaps']==0
    gate=lambda k:counts[k][1]>=48 and limits[k]>.5
    results=dict(verified=q['verified'],strength_order=['weak','strong'],complete=counts,wilson_lower_strong=limits,
                 scalar_eligible=cal['scalar_qualifies'],scalar_confirmed=bool(valid and cal['scalar_qualifies'] and gate('strong_cut')),
                 neural_eligible=bool(heads),neural_confirmed=bool(valid and heads and all(gate(f'strong_reader_{s}') for s in range(len(heads)))))
    (root/'556.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('train','collect','score'));p.add_argument('root',type=Path);a=p.parse_args()
    if a.mode=='train':training(a.root)
    elif a.mode=='collect':collect(a.root)
    else:score(a.root)
