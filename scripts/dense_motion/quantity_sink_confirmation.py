"""Independent signed-event test for a frozen binary reader given a known empty view."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from dense_motion.quantity_sink_membership_fit import model,pixels


def read(p):
    return json.loads(p.read_text())


def evaluate(data, fit):
    manifest=read(data/'manifest.json')
    keys=read(data/'test-key.json')
    grades=read(data/'states.json')
    cal=read(data/'selected-empty.json')
    geometry=read(data/'geometry.json')
    calibration=read(fit/'calibration.json')
    imgs={}
    for c in manifest:
        for end in (0,-1):
            name=c['frames'][end]
            a=cv2.cvtColor(cv2.imread(str(data/f"clip{c['idx']}"/name)),cv2.COLOR_BGR2RGB)
            h,w=a.shape[:2]
            session=c['uri'].split('/raw/traj_')[0]
            poly=np.array(geometry[session],dtype='float32')*np.array([w/300,h/225],dtype='float32')
            M=cv2.getPerspectiveTransform(poly,np.float32([[0,0],[63,0],[63,63],[0,63]]))
            imgs[c['idx'],end]=[cv2.resize(a,(64,64),interpolation=cv2.INTER_AREA),
                                cv2.warpPerspective(a,M,(64,64),borderMode=cv2.BORDER_REPLICATE)]
    rows=[dict(blind_id=i,episode=ci,end=t,room=manifest[ci]['room'],uri=manifest[ci]['uri'],
               image=manifest[ci]['frames'][t],state=g,pred={}) for i,((ci,t),g) in enumerate(zip(keys,grades,strict=True))]
    for seed in (0,1):
        for arm,v in enumerate(('full','rim')):
            name=f'{seed}-{v}-aligned';net=model().eval()
            net.load_state_dict(torch.load(fit/'results'/(name+'.pt'),map_location='cpu',weights_only=True))
            inds=list(imgs)
            with torch.no_grad():vals=net(pixels(np.stack([imgs[k][arm] for k in inds]),'cpu'))[:,0].tolist()
            score=dict(zip(inds,vals))
            for r in rows:
                value=score[r['episode'],r['end']]
                r['pred'][name+'-raw']=int(value>0)
                c=cal[r['room']]
                r['pred'][name+'-ref']=int(value-score[tuple(c)]+calibration[name]['source_empty_median']>0) if c else None
    events=[]
    for c in manifest:
        if c['cal']:continue
        a,b=sorted([r for r in rows if r['episode']==c['idx']],key=lambda r:-r['end'])
        truth=b['state']-a['state'] if None not in (a['state'],b['state']) else None
        preds={name:b['pred'][name]-v if v is not None else None for name,v in a['pred'].items()}
        events.append(dict(episode=c['idx'],uri=c['uri'],room=c['room'],source_route=c['action'],
                           signed=truth,pred=preds))
    summary={}
    for name in rows[0]['pred']:
        states={}
        for room in sorted(cal):
            states[room]={}
            for y in (0,1):
                rr=[r for r in rows if r['room']==room and r['state']==y]
                states[room][y]=[sum(r['pred'][name]==y for r in rr),len(rr)]
        signed={}
        for d in (-1,0,1):
            rr=[r for r in events if r['signed']==d]
            signed[d]=[sum(r['pred'][name]==d for r in rr),len(rr)]
        cells=[*signed.values(),*[v for room in states.values() for v in room.values()]]
        summary[name]=dict(states=states,events=signed,passed=all(n>=4 and correct>=.75*n for correct,n in cells))
    return dict(images=rows,events=events,summary=summary,reference=cal,calibrations=geometry)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('fit',type=Path)
    a=p.parse_args()
    z=evaluate(a.data,a.fit)
    (a.fit/'confirmation.json').write_text(json.dumps(z,indent=2)+'\n')
    for k,r in z['summary'].items():print(k,r)
