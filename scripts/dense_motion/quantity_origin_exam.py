"""Score paired demonstrations, then replay the frozen detector on physical additions and motion."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from dense_motion.quantity_change_candidates import candidates, read, shift
from dense_motion.quantity_change_exam import probability
from dense_motion.quantity_origin_features import describe
from dense_motion.quantity_scene_stock_data import groups
from dense_motion.quantity_visible_records import score


def dump(path, value):
    path.write_text(json.dumps(value,indent=2)+'\n')


def source_check(source, fits):
    manifest=json.loads((source/'pairs.json').read_text())
    data=np.load(source/'matched.npz')
    frames=data['rgb'];dest=data['destination_yx']
    rows=[]
    for i,row in enumerate(manifest):
        if row['split']!='source_check':continue
        a,b,f=frames[i];p=dest[i]
        features=[describe(a,f,p),describe(b,f,p)]
        last=describe(f,f,p)
        scores={k:[probability(model,v) for v in ([last,last] if k.startswith('final') else features)]
                for k,model in fits.items()}
        rows.append(dict(index=i,scene=row['scene'],view=row['view'],scores=scores))
    summary={}
    for k in fits:
        good=[(r['scene'],r['scores'][k][0]<=.5,r['scores'][k][1]>.5) for r in rows]
        scenes={scene:sum(a and b for s,a,b in good if s==scene) for scene,_,_ in good}
        assert len(scenes)==5 and all(sum(s==scene for s,_,_ in good)==24 for scene in scenes)
        summary[k]=dict(move=sum(a for _,a,_ in good),copy=sum(b for _,_,b in good),both=sum(scenes.values()),scenes=scenes)
    passed=all(summary[k]['both']>=96 and min(summary[k]['scenes'].values())>=18 for k in ['aligned0','aligned1'])
    return dict(rows=rows,summary=summary,passed=passed)


def propose(before,after,origin,detectors,readers):
    visible,props=candidates(before,after,origin)
    data=[]
    for point,region,features,_ in props:
        accepted=[probability(detectors['aligned'+str(i)],features)>.5 for i in range(2)]
        whole=describe(before,after,point)
        votes=[probability(readers['aligned'+str(i)],whole) for i in range(2)]
        data.append((point,region,accepted,votes))
    return visible,data


def floor_check(bank,base,detectors,readers):
    rows=[]
    for scene,views in bank.items():
        for view,paths in views.items():
            files=[base/p for p in paths[:3]]
            frames=[read(p) for p in files]
            masks=[np.array(Image.open(p.parent.parent/'label'/p.name)) for p in files]
            background=set(np.unique(masks[0]))
            for steps in [[('one',1,frames[1]),('two',2,frames[2])],[('unchanged',0,shift(frames[0],1,-1,8))]]:
                before=frames[0];records={k:[] for k in ['base0','base1','veto0','veto1']}
                for step,n,after in steps:
                    visible,props=propose(before,after,frames[0],detectors,readers)
                    new_ids=set(np.unique(masks[n]))-set(np.unique(masks[max(0,n-1)]))
                    labels=score([p[0] for p in props],masks[n],background,n)['labels']
                    attempts=[dict(point=p,label=z,original=acc,addition_probability=probs) for (p,_,acc,probs),z in zip(props,labels)]
                    result={}
                    for arm,points in records.items():
                        seed=int(arm[-1])
                        kept=[p for p in points if visible[p]]
                        for point,region,acc,probs in props:
                            if acc[seed] and (arm.startswith('base') or probs[seed]>.5) and not any(region[p] for p in kept):
                                kept.append(point)
                        records[arm]=kept
                        result[arm]=score(kept,masks[n],background,n)
                    rows.append(dict(scene=scene,view=view,step=step,photo=paths[n],added=sorted(map(int,new_ids)),proposals=attempts,methods=result))
                    before=after
    summary={arm:{v:{step:sum(r['methods'][arm]['grounded'] for r in rows if r['view']==v and r['step']==step)
                     for step in ('one','two','unchanged')} for v in ('bottom','top')} for arm in rows[0]['methods']}
    return dict(summary=summary,rows=rows)


def motion_check(windows,base,detectors,readers):
    rows=[]
    for row in windows:
        folder=base/row['recording']/row['camera']
        a,b=[read(folder/f'color_{row[k]:06}.jpg') for k in ('start','end')]
        _,props=propose(a,b,a,detectors,readers)
        counts={}
        for seed in range(2):
            counts['base'+str(seed)]=sum(acc[seed] for _,_,acc,_ in props)
            counts['veto'+str(seed)]=sum(acc[seed] and probs[seed]>.5 for _,_,acc,probs in props)
        rows.append(dict(**row,counts=counts))
    return dict(rows=rows,summary={k:[sum(r['counts'][k]==0 for r in rows if r['all_visible']),sum(r['counts'][k]==0 for r in rows)] for k in counts})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);p.add_argument('--ocid',type=Path,required=True);p.add_argument('--hocap',type=Path,required=True)
    args=p.parse_args();r=args.study;home=r.parent
    get=lambda f:json.loads(f.read_text())
    readers=get(r/'results/readers.json');source=source_check(home/'quantity-move-or-copy/constructed',readers)
    dump(r/'source-exam.json',source);print('source',source['passed'],source['summary'],flush=True)
    if source['passed']:
        detectors=get(home/'quantity-change-filter/results/filters.json')
        panel=get(home/'quantity-visible-records/next-floor-manifest.json')
        floor=floor_check(groups(panel,'development'),args.ocid,detectors,readers)
        prior=get(home/'quantity-change-filter/exam.json')['development']['summary']
        assert all(floor['summary']['base'+str(i)]==prior['aligned'+str(i)] for i in range(2))
        motion=motion_check(get(home/'quantity-change-filter/motion-windows.json'),args.hocap,detectors,readers)
        previous=get(home/'quantity-change-filter/motion-exam.json')
        assert all(row['counts']['base'+str(i)]==old['records']['aligned'+str(i)] for row,old in zip(motion['rows'],previous,strict=True) for i in range(2))
        passed=all(min(scores.values())>=11 for i in range(2) for scores in floor['summary']['veto'+str(i)].values()) and all(motion['summary']['veto'+str(i)][0]>=4 for i in range(2))
        print('development',passed,floor['summary'],motion['summary'],flush=True)
        dump(r/'transfer.json',dict(floor=floor,motion=motion,passed=passed))
        if passed:
            dump(r/'confirmation-floor.json',floor_check(groups(panel,'confirmation'),args.ocid,detectors,readers))
