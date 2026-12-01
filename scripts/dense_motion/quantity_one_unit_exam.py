"""Score physical counts, new-object locations and genuine area-opposed contrasts."""
import argparse
import json
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(path.read_text())


def exact(value):
    return int(np.rint(value))


def exam(root):
    manifest=read(root/'manifest.json')
    areas=read(root/'support.json')
    gold={(r['scene'],r['view'],r['stock']):r for r in read(root/'gold.json')}
    maps=np.load(root/'results/maps.npz')
    source_area=np.median([r['pixels'][0] for v in areas['source'].values() for r in v['scenes']])
    lookup={(r['scene'],v):r['pixels'] for v,w in areas['development'].items() for r in w['scenes']}
    rows=[]
    for rec in manifest:
        n=rec['stock']
        if rec['split']!='development' or n==0:
            continue
        row=dict(scene=rec['scene'],view=rec['view'],stock=n,photo=rec['path'],models={})
        actual=gold[rec['scene'],rec['view'],n]
        for name in maps.files:
            patch=maps[name].astype('float64')
            end=rec['row'];start=rec['origin']
            local=patch[end]-patch[end-1]
            peak=int(local.argmax())
            value=float((patch[end]-patch[start]).sum())
            row['models'][name]=dict(value=value,number=exact(value),increment=float(local.sum()),
                         peak=peak,peak_value=float(local[peak]),located=bool(local[peak]>0 and peak in actual['cells']),
                         target_contribution=float(local[actual['cells']].sum()),
                         target_cells=actual['cells'])
        area=lookup[rec['scene'],rec['view']][n-1]/source_area
        row['models']['area']=dict(value=float(area),number=exact(area))
        row['models']['one']=dict(value=1.,number=1)
        rows.append(row)
    summary={}
    names=rows[0]['models'].keys()
    for name in names:
        views={}
        for v in ('top','bottom'):
            lookup={(r['scene'],r['stock']):r['models'][name] for r in rows if r['view']==v}
            groups={}
            for n in (1,2):
                q=[r for (g,d),r in lookup.items() if d==n]
                groups[n]=dict(n=len(q),exact=sum(r['number']==n for r in q),
                               mean=float(np.mean([r['value'] for r in q])))
                if name in maps:
                    groups[n].update(located=sum(r['located'] for r in q),
                                     joint=sum(r['number']==n and r['located'] for r in q))
            pairs=[(lookup[(a,1)],lookup[(b,2)]) for a,b in areas['development'][v]['area_opposed']]
            views[v]=dict(stocks=groups,opposed=dict(n=len(pairs),ordered=sum(b['value']>a['value'] for a,b in pairs),
                                    exact=sum(a['number']==1 and b['number']==2 for a,b in pairs)))
        qualified=name in maps and all(q['opposed']['exact']>=7 and all(s['exact']>=5 and s['located']>=5 for s in q['stocks'].values()) for q in views.values())
        summary[name]=dict(qualified=qualified,views=views)
    return dict(source_area_median=float(source_area),models=summary,rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('study',type=Path)
    args=p.parse_args()
    result=exam(args.study)
    (args.study/'exam.json').write_text(json.dumps(result,indent=2)+'\n')
    for n,r in result['models'].items():print(n,r)
