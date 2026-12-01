"""Score state transfer and signed changes on the same real episodes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_sink_membership_fit import model, pixels


def read(path):
    return json.loads(path.read_text())


def evaluate(root, old):
    data = np.load(root/'eval.npz')
    x,y,reference = (data[k] for k in ('x','y','reference'))
    records = read(root/'key.json')
    target = ~reference & (y>=0)
    models = {}
    source = reference & (y>=0)
    for seed in (0,1):
        for i,arm in enumerate(('full','rim')):
            for kind in ('aligned','shuffle'):
                key=f'{seed}-{arm}-{kind}'
                net=model()
                net.load_state_dict(torch.load(root/'results'/(key+'.pt'),map_location='cpu',weights_only=True))
                with torch.no_grad():
                    models[key]=(net(pixels(x[:,i],'cpu'))[:,0]>0).numpy().astype(int)
    models['constant']=np.ones(len(x),int)
    def state_scores(mask, pred):
        return {str(v):dict(n=int((mask&(y==v)).sum()),correct=int((mask&(y==v)&(pred==y)).sum())) for v in (0,1)}
    state={k:dict(source=state_scores(source,v),second=state_scores(target,v)) for k,v in models.items()}
    all_events = {c['source']:c for c in read(old/'transfer-results.json')['queries']}
    by_clip={}
    for i,r in enumerate(records):
        if not reference[i]:
            by_clip.setdefault(r['clip'],{})[r['time']]=i
    events=[]
    for clip,ends in by_clip.items():
        a,b=ends[0],ends[1]
        independent = int(y[b]-y[a]) if min(y[a],y[b])>=0 else None
        prior = all_events[clip]
        preds={}
        for name,v in models.items():
            delta=int(v[b]-v[a]);preds[name]=[delta,-delta]
        preds.update({'prior-'+k:v for k,v in prior['predictions'].items()})
        events.append(dict(source=clip,ids=[a,b],single_frame_grade=independent,
                           previous_clip_grade=prior['confirmed'],outcomes=preds))
    return dict(states=state,events=events,
                predictions={k:v.tolist() for k,v in models.items()},
                independent_target_ids=np.flatnonzero(target).tolist())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('study',type=Path)
    p.add_argument('previous',type=Path)
    a=p.parse_args()
    d=evaluate(a.study,a.previous)
    (a.study/'exam.json').write_text(json.dumps(d,indent=2)+'\n')
    for k,v in d['states'].items():
        if 'shuffle' not in k:print(k,v['second'])
    print('paired grades',[(r['single_frame_grade'],r['previous_clip_grade']) for r in d['events']])
