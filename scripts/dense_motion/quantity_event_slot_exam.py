"""Evaluate exchangeable event predictions with unchanged real pair and history scoring."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_signed_frame_exam import study
from dense_motion.quantity_event_slot_fit import EventSlots


def read_slots(net,a,b,ref,support):
    classes,locations=net(a,b,ref)
    classes=classes.argmax(-1).numpy()
    locations=locations.numpy().reshape(len(support),2,24,32)
    result=[]
    for labels,field,valid in zip(classes,locations,support):
        pts=[]
        if valid.any():
            for kind,z in zip(labels,field):
                if kind!=2:
                    y,x=np.unravel_index(np.where(valid,z,-np.inf).argmax(),valid.shape)
                    pts.append([1 if kind==0 else -1,int(y),int(x)])
        result.append(pts)
    return result


def run(data,home):
    torch.set_num_threads(1);out=home/'quantity-event-slots';nets=[]
    for s in (0,1):
        for arm in ('aligned','shuffled'):
            net=EventSlots().eval();net.load_state_dict(torch.load(out/'results'/f'{s}-{arm}.pt',map_location='cpu',weights_only=True));nets.append(net)
    table=json.loads((home/'quantity-real-stock/verified-table-files.json').read_text())
    dev=study(data,[r for r in table if r['split']=='validation'],nets,read_slots)
    rgb=json.loads((home/'quantity-region-votes/temporal.json').read_text())['summary']
    prior=json.loads((home/'quantity-signed-frames/exam.json').read_text())['development']['views']
    checks=[]
    for v,stats in dev['views'].items():
        off=('-2','-1','1','2')
        for i in (0,2):
            h=dev['histories'][v]
            checks.append(dict(view=v,seed=i//2,sets=all(stats[k]['full'][i]>=.9*stats[k]['n'] for k in off),
                               empty=stats['0']['full'][i]==stats['0']['n'],
                               control=np.mean([(stats[k]['full'][i]-stats[k]['full'][i+1])/stats[k]['n'] for k in off])>=.1,
                               baselines=all(stats[k]['full'][i]>max(rgb[v][k]['full'],prior[v][k]['full'][i]) for k in off),
                               final=h['final'][i]>=.9*h['n'],whole=h['whole'][i]>=.8*h['n']))
    ok=all(all(r[k] for k in ('sets','empty','control','baselines','final','whole')) for r in checks)
    report=dict(order=['aligned0','shuffled0','aligned1','shuffled1'],qualified=ok,checks=checks,development=dev)
    if ok:
        floor=json.loads((home/'quantity-real-insertions/source.json').read_text())
        report['floor']=study(data,[r for r in floor if r['group'].startswith('ARID20/floor/')],[nets[0],nets[2]],read_slots)
    (out/'exam.json').write_text(json.dumps(report,separators=(',',':'),default=lambda v:v.item()))
    print(ok,{v:{d:r['full'] for d,r in s.items()} for v,s in dev['views'].items()},dev['histories'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('home',type=Path);a=p.parse_args();run(a.data,a.home)
