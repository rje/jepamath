"""Apply the frozen object-record filter to two acquired additions on staged floor layouts."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from dense_motion.quantity_change_candidates import candidates, read, shift
from dense_motion.quantity_scene_stock_data import groups
from dense_motion.quantity_visible_records import score, update


def probability(fit, features):
    a,b,c,d=map(np.asarray,fit['weights'])
    hidden=np.tanh(a@((features-fit['mean'])/fit['scale'])+b)
    return float(1/(1+np.exp(-(c@hidden+d).item())))


def examine(bank, data, fits):
    rows=[]
    for scene,views in sorted(bank.items()):
        for view,paths in sorted(views.items()):
            files=[data/p for p in paths[:3]]
            frames=[read(p) for p in files]
            masks=[np.array(Image.open(p.parent.parent/'label'/p.name)) for p in files]
            initial_ids=set(np.unique(masks[0]))
            for route in [[('one',1,frames[1]),('two',2,frames[2])],
                          [('unchanged',0,shift(frames[0],1,-1,8))]]:
                records={k:[] for k in ['prior','sensitive','photometric',*fits]}
                previous=frames[0]
                for step,count,frame in route:
                    visible,props=candidates(previous,frame,frames[0])
                    scores={k:[probability(fit,p[2]) for p in props] for k,fit in fits.items()}
                    points=[p[0] for p in props]
                    ground=score(points,masks[count],initial_ids,count)
                    added_ids=set(np.unique(masks[count]))-set(np.unique(masks[max(0,count-1)]))
                    row=dict(scene=scene,view=view,step=step,photo=paths[count],candidates=points,
                             candidate_labels=ground['labels'],added_ids=sorted(map(int,added_ids)),scores=scores,methods={})
                    for name in records:
                        if name=='prior':
                            kept=update(previous,frame,frames[0],records[name],32,48)
                        else:
                            kept=[p for p in records[name] if visible[p]]
                            for i,(point,region,_,tolerant) in enumerate(props):
                                accept=(name=='sensitive' or (name=='photometric' and tolerant>=24)
                                        or (name in fits and scores[name][i]>.5))
                                if accept and not any(region[p] for p in kept):
                                    kept.append(point)
                        records[name]=kept
                        row['methods'][name]=score(kept,masks[count],initial_ids,count)
                    rows.append(row)
                    previous=frame
    names=list(rows[0]['methods'])
    summary={name:{v:{step:sum(r['methods'][name]['grounded'] for r in rows
                               if r['view']==v and r['step']==step) for step in ('one','two','unchanged')}
                   for v in ('top','bottom')} for name in names}
    return dict(layouts=len(bank),rows=rows,summary=summary)


def qualifies(result,minimum):
    s=result['summary'];n=result['layouts']
    for seed in (0,1):
        arm=s[f'aligned{seed}']
        if any(min(v['one'],v['two'])<minimum or v['unchanged']<n-2 for v in arm.values()):
            return False
        for control in ('prior',f'shuffled{seed}'):
            if sum(v['two'] for v in arm.values())-sum(v['two'] for v in s[control].values())<2:
                return False
    return True


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('data','manifest','study'):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    manifest=json.loads(args.manifest.read_text())
    fits=json.loads((args.study/'results/filters.json').read_text())
    result={}
    for split,minimum in [('development',11),('confirmation',10)]:
        experiment=examine(groups(manifest,split),args.data,fits)
        experiment['passed']=qualifies(experiment,minimum)
        result[split]=experiment
        (args.study/'exam.json').write_text(json.dumps(result,indent=2)+'\n')
        print(split,experiment['passed'],experiment['summary'],flush=True)
        if not experiment['passed']:
            break
