"""Score genuine disjoint one-versus-two changes when visual area supports or opposes count."""
import argparse,json
from pathlib import Path
from itertools import product
import numpy as np
from scipy.ndimage import median_filter
from dense_motion.quantity_real_insert_source import read
from dense_motion.quantity_temporal_real_units import residual
from dense_motion.quantity_scene_stock_data import groups


def contrasts(images,admitted):
    areas={(k,d):int(median_filter(residual(images[k+d],images[k])>=24,3,mode='constant').sum())
           for k,d in admitted}
    one=sorted(k for k,d in areas if d==1);two=sorted(k for k,d in areas if d==2)
    cases=[]
    for single,double in product(one,two):
        if not (single+1<double or double+2<single):continue
        a,b=areas[single,1],areas[double,2]
        if min(a,b)<=0:continue
        condition='opposed' if a>=1.25*b else ('aligned' if b>=1.25*a else None)
        if condition:cases.append(dict(single=single,double=double,condition=condition,areas=[a,b]))
    return cases


def run(data,home):
    out=home/'quantity-event-slots'
    m=json.loads((home/'quantity-real-stock/verified-table-files.json').read_text())
    def bank(file):
        rows=json.loads(file.read_text())['development']['rows']
        return {(r['group'],r['k'],r['d']):r['models'] for r in rows}
    slots=bank(out/'exam.json');heat=bank(home/'quantity-signed-frames/exam.json')
    raw=json.loads((home/'quantity-region-votes/temporal.json').read_text())['rows']
    rgb={(r['group'],r['k'],r['offset']):r for r in raw}
    cases=[]
    for record in m:
        if record['split']!='validation':continue
        g=record['group'];images=[read(data/p) for p in record['frames']]
        allowed=[(k,d) for d in (1,2) for k in range(len(images)-d)]
        for c in contrasts(images,allowed):
            a=(g,c['single'],1);b=(g,c['double'],2)
            def metrics(p,q):return [int(q['votes']>p['votes']),int(q['full'] and p['full'])]
            c.update(group=g,view=g.split('/')[2],outcome=[metrics(z[a][i],z[b][i]) for z in (slots,heat) for i in (0,2)]+[metrics(rgb[a],rgb[b])])
            cases.append(c)
    summary={}
    for v in ('top','bottom'):
        summary[v]={}
        for cond in ('opposed','aligned'):
            rr=[r for r in cases if r['view']==v and r['condition']==cond];layouts=sorted({r['group'] for r in rr})
            scores=np.array([np.mean([r['outcome'] for r in rr if r['group']==g],axis=0) for g in layouts])
            summary[v][cond]=dict(comparisons=len(rr),layouts=len(layouts),mean=scores.mean(0).tolist(),layout_scores=scores.tolist())
    association=all(min(q['layouts'] for q in v.values())>=5 and all(v['aligned']['mean'][s][0]-v['opposed']['mean'][s][0]>=.20 for s in (0,1)) for v in summary.values())
    mtrain=groups(json.loads((home/'quantity-local-real-stock/source.json').read_text()),'train')
    audited=json.loads((home/'quantity-region-votes/temporal-source.json').read_text())['rows']
    detail=[];training={}
    for v in ('top','bottom'):
        ua={1:[],2:[]};layouts=0
        for g,views in mtrain.items():
            rows=[r for r in audited if r['group']==g and r['view']==v and r['accepted']]
            key={(r['k'],r['d']):r for r in rows}
            z=[r for r in contrasts([read(data/p) for p in views[v]],key) if r['condition']=='opposed']
            if z:layouts+=1
            for d,col in ((1,'single'),(2,'double')):
                ua[d].extend(key[k,d]['correct'] for k in {r[col] for r in z})
            detail.extend([dict(group=g,view=v,**r) for r in z])
        training[v]=dict(layouts=layouts,count=[len(ua[d]) for d in (1,2)],correct=[sum(ua[d]) for d in (1,2)])
    source=all(v['layouts']>=8 and v['count'][1]>=30 and all(c>=.9*n for c,n in zip(v['correct'],v['count'])) for v in training.values())
    report=dict(order=['slot0','slot1','heatmap0','heatmap1','RGB'],outcomes=['strictly larger for two','both localized'],
                association=association,source=source,development=summary,training=training,cases=cases,training_cases=detail)
    (out/'area.json').write_text(json.dumps(report,separators=(',',':')))
    print(association,source,training,{v:{k:[r['comparisons'],r['layouts'],r['mean'][:2]] for k,r in s.items()} for v,s in summary.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('home',type=Path);a=p.parse_args();run(a.data,a.home)
