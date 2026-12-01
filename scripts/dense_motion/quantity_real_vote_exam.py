"""Score detected locations against distinct native object masks in real photographs."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from dense_motion.quantity_real_insert_exam import paired_summary
from dense_motion.quantity_real_insert_source import read
from dense_motion.quantity_real_vote_fit import VoteReader,peaks
from dense_motion.quantity_scene_stock_data import groups


def labels(rgb):
    with Image.open(rgb.parent.parent/'label'/rgb.name) as image:
        return np.array(image)


def teacher_exam(data,manifest,targets):
    setups=groups(manifest,'train');rows=[]
    for g,group in enumerate(sorted(setups)):
        for v,view in enumerate(('top','bottom')):
            files=[data/p for p in setups[group][view]];before=labels(files[0])
            for i,path in enumerate(files[1:]):
                after=labels(path)
                new=np.setdiff1d(np.unique(after),np.unique(before));assert len(new)==1
                positions=targets['points'][g][v][i]
                marks=[bool(after[2+20*y,2+20*x]==new[0]) for y,x in positions]
                item=after==new[0];coverage=[]
                for y0,y1,x0,x1 in targets['rectangles'][g][v][i]:
                    coverage.append(float(item[y0*5:y1*5,x0*5:x1*5].sum()/item.sum()))
                rows.append(dict(group=group,view=view,k=i+1,marks=marks,coverage=coverage))
                before=after
    return dict(rows=rows,n=len(rows),on_arrival=np.sum([r['marks'] for r in rows],0).tolist(),
                mean_coverage=np.mean([r['coverage'] for r in rows],0).tolist())


@torch.inference_mode()
def evaluate(data,records,nets,location_reader=None):
    raw=[];details=[]
    for r in records:
        photos=[data/p for p in r['frames']]
        rgb=np.stack([read(p) for p in photos])
        images=torch.from_numpy(rgb).permute(0,3,1,2).float()/255
        m=np.stack([labels(p) for p in photos]);base=np.unique(m[0])
        area=abs(rgb.astype('i2')-rgb[:1]).max(-1).clip(0,48).mean((1,2))
        counts=[];coords=[]
        for net in nets:
            empty=images[:1].expand_as(images)
            if location_reader is None:
                locations=[peaks(z) for z in net(images,empty).numpy()]
            else:
                locations=location_reader(net,images,empty)
            coords.append(locations);counts.append([len(pt) for pt in locations])
        raw.append(dict(group=r['group'],counts=counts,area=area.tolist()))
        for k,mask in enumerate(m):
            items=np.setdiff1d(np.unique(mask),base);assert len(items)==k
            metrics=[]
            for loc in coords:
                ids=[int(mask[2+y*20,2+x*20]) for y,x in loc[k]]
                objects=[i for i in ids if i in items];hits=len(set(objects))
                metrics.append(dict(correct=len(ids)==hits==k,hits=hits,miss=k-hits,duplicate=len(objects)-hits,
                                    background=len(ids)-len(objects),points=loc[k]))
            details.append(dict(group=r['group'],k=k,methods=metrics))
    views=paired_summary(raw)
    for v,r in views.items():
        which=lambda group:group.split('/')[2]==v
        nonempty=[s for s in details if which(s['group']) and s['k']>0]
        refs=[s for s in details if which(s['group']) and s['k']==0]
        scene=[s for s in raw if which(s['group'])]
        inverse=np.diff([s['area'] for s in scene],axis=-1)<0
        deltas=np.diff([s['counts'] for s in scene],axis=-1).transpose(1,0,2)[:,inverse]
        r.update(n=len(nonempty),inversions=int(inverse.sum()),inverse_sign=(deltas>0).mean(1).tolist() if inverse.any() else [None]*len(nets),
                 empty_errors=[sum(bool(s['methods'][i]['points']) for s in refs) for i in range(len(nets))])
        for metric in ('hits','duplicate','miss','background','correct'):
            r[metric]=[sum(s['methods'][i][metric] for s in nonempty) for i in range(len(nets))]
        r['objects']=sum(s['k'] for s in nonempty)
    return dict(views=views,raw=raw,locations=details)


def run(data,out):
    torch.set_num_threads(1)
    training=out.parent/'quantity-local-real-stock'
    manifest=json.loads((out.parent/'quantity-real-stock/verified-table-files.json').read_text())
    train=json.loads((training/'source.json').read_text())
    t=json.loads(Path(__file__).with_name('real-vote-targets.json').read_text())
    names=[];nets=[]
    for s in (0,1):
        for arm in ('aligned','displaced'):
            name=f'{s}-{arm}';net=VoteReader().eval()
            net.load_state_dict(torch.load(out/'results'/f'{name}.pt',map_location='cpu',weights_only=True))
            nets.append(net);names.append(name)
    report=dict(order=names,teacher=teacher_exam(data,train,t),train=evaluate(data,train,nets))
    dev=evaluate(data,[r for r in manifest if r['split']=='validation'],nets)
    report['development']=dev;report['eligible']=[]
    for a in (0,1):
        if all(r['exact'][i]>=.8 and r['signed'][i]>=.9 and r['correct'][i]>=.8*r['n'] and r['inverse_sign'][i] is not None and r['inverse_sign'][i]>=.8
               for r in dev['views'].values() for i in (a,a+2)):
            report['eligible'].append(t['order'][a])
            report.setdefault('independent',{})[t['order'][a]]=evaluate(data,[r for r in manifest if r['split']=='test'],[nets[a],nets[a+2]])
    (out/'exam.json').write_text(json.dumps(report,separators=(',',':')))
    print('teacher',report['teacher']['on_arrival'],'eligible',report['eligible'],flush=True)
    for split in ('train','development'):
        for v,r in report[split]['views'].items():
            print(split,v,{k:r[k] for k in ('exact','signed','inverse_sign','correct','n','hits','miss','duplicate','background','empty_errors')},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    run(a.data,a.out)
