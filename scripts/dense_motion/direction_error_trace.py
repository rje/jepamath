"""Separate excess and missing group edges after directional practice on the independent branch panel."""
from itertools import product
from pathlib import Path
import argparse
import json
import numpy as np
from dense_motion.direction_practice_score import read, predictions, physical_queries, draws, describe
from dense_motion.temporal_connection_score import world_counts, TRUTH

def run(root, baseline):
    rd=draws(4,16,469817)
    base=json.loads((root/('branch-baseline.json' if baseline else 'branch-final.json')).read_text())['systems']
    stats,coverage={},{}
    for s in (0,1):
        b=read(root.parent/'direction-balanced-held/bank',s)
        known=np.isfinite(b['y'])
        true=b['y']==0
        for arm,native in predictions(root,b,s,baseline):
            methods={'native':native,'cut':native & ~(known & ~true),'add':native | (known & true),'both':np.where(known,true,native)}
            coverage[f'{s}_{arm}']=dict(total=len(known),known=int(known.sum()),false_joins=int((native&known&~true).sum()),missed_joins=int((~native&known&true).sum()))
            for method,pred in methods.items():
                hits,_=physical_queries(b,pred,settings=6)
                counts=world_counts(b,pred,{(q,g):8 for q,g in product((0,1),range(6))})
                for d in (0,1):
                    cases=list(product((0,1),range(3)))
                    complete=[];under=[];over=[];wrong=[];direct=[]
                    for q,g in cases:
                        h=hits[:,q,3*d+g]
                        p=counts[q,3*d+g]
                        joint=h.all((1,2))
                        if method=='native':
                            assert abs(joint.mean()-base[f'{s}_{d}_{q}_{g}_{arm}']['complete'][0])<1.e-9
                        complete.append(joint);direct.append(h.mean((1,2)));under.append((p<TRUTH).mean(1));over.append((p>TRUTH).mean(1))
                        wrong.append(((p==TRUTH)&~h.all(2)).mean(1))
                    key=f'{s}_{arm}_{d}_{method}'
                    stats[key]={label:describe(np.mean(val,0),rd) for label,val in [('complete',complete),('direct',direct),('below_count',under),('above_count',over),('correct_count_wrong_membership',wrong)]}
    fname='trace-baseline.json' if baseline else 'trace-final.json'
    (root/fname).write_text(json.dumps(dict(methods=stats,coverage=coverage),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--baseline',action='store_true')
    a=p.parse_args()
    run(a.root,a.baseline)
