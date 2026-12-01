"""Score signed, localized changes on real tabletop histories without a frame-count cue."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter,label,distance_transform_edt
from dense_motion.quantity_real_insert_source import read
from dense_motion.quantity_real_vote_exam import labels


def residual(a,b):
    delta=a.astype('i2')-b
    return abs(delta-np.median(delta,axis=(0,1))).max(-1)


def proposals(a,b,bg):
    changed=residual(b,a)>=24
    difference=residual(b,bg)-residual(a,bg)
    points=[]
    for sign in (1,-1):
        field=median_filter(changed&(sign*difference>=8),size=3,mode='constant')
        cc,n=label(field,np.ones((3,3)))
        for i in range(1,n+1):
            region=cc==i
            if region.sum()<6:continue
            dist=distance_transform_edt(region);sample=dist[::4,::4]
            if sample.max()>0:y,x=np.array(np.unravel_index(sample.argmax(),sample.shape))*4
            else:y,x=np.unravel_index(dist.argmax(),dist.shape)
            points.append([sign,int(y),int(x)])
    return points


def trajectories():
    # Uniform over legal length-12 offset paths conditional on endpoint.
    rng=np.random.default_rng(156721);paths=[]
    for end in range(11):
        ways=np.zeros((13,11),dtype='i8');ways[0,end]=1
        for n in range(1,13):
            for k in range(11):ways[n,k]=ways[n-1,max(k-2,0):min(k+3,11)].sum()
        for _ in range(50):
            path=[0]
            for n in range(12,0,-1):
                k=path[-1];choices=np.arange(max(k-2,0),min(k+3,11))
                w=ways[n-1,choices];path.append(int(rng.choice(choices,p=w/w.sum())))
            assert path[-1]==end
            paths.append(path)
    return paths


def run(data,home):
    out=home/'quantity-region-votes'
    manifest=json.loads((home/'quantity-real-stock/verified-table-files.json').read_text())
    paths=trajectories();rows=[];histories=[]
    for rec in manifest:
        if rec['split']!='validation':continue
        files=[data/p for p in rec['frames']]
        images=[read(p) for p in files];masks=[labels(p) for p in files]
        present=[set(np.unique(m))-set(np.unique(masks[0])) for m in masks]
        assert list(map(len,present))==list(range(11))
        cache={}
        def capture(k,shifted):
            image=images[k]
            if shifted:image=(image.astype('i2')+np.array([8,-5,11])).clip(0,255).astype('u1')
            return image
        def event_for(k,dest,old_shift,new_shift):
            key=(k,dest,old_shift,new_shift)
            if key in cache:return cache[key]
            actual=dest-k
            pts=proposals(capture(k,old_shift),capture(dest,new_shift),images[0]);votes=sum(p[0] for p in pts)
            adding=present[dest]-present[k];leaving=present[k]-present[dest]
            matched=[];extra=0
            for sign,y,x in pts:
                mask=masks[dest] if sign==1 else masks[k]
                item=int(mask[2+y*5,2+x*5]);wanted=adding if sign==1 else leaving
                if item in wanted:matched.append([sign,item])
                else:extra+=1
            distinct=len(set(map(tuple,matched)))
            result=dict(group=rec['group'],k=k,end=dest,offset=actual,votes=votes,points=pts,net=votes==actual,
                        full=len(pts)==distinct==abs(actual),hits=distinct,miss=abs(actual)-distinct,
                        duplicate=len(matched)-distinct,unrelated=extra)
            cache[key]=result
            return result
        for k in range(11):
            for dest in range(max(0,k-2),min(11,k+3)):
                rows.append(event_for(k,dest,False,k==dest))
        for path in paths:
            all_sets=all_totals=True;count=0;shifted=False
            for k,dest in zip(path,path[1:]):
                new_shift=(not shifted) if k==dest else False
                event=event_for(k,dest,shifted,new_shift);shifted=new_shift
                count+=event['votes'];all_sets&=event['full'];all_totals&=count==dest
            histories.append(dict(group=rec['group'],end=path[-1],predicted=count,final=count==path[-1],whole=all_totals,sets=all_sets))
    summary={};pathscores={}
    for view in ('top','bottom'):
        rv=[r for r in rows if r['group'].split('/')[2]==view]
        h=[r for r in histories if r['group'].split('/')[2]==view]
        pathscores[view]={k:sum(r[k] for r in h) for k in ('whole','final','sets')};pathscores[view]['n']=len(h)
        summary[view]={}
        for d in range(-2,3):
            rr=[r for r in rv if r['offset']==d]
            summary[view][d]={k:sum(r[k] for r in rr) for k in ('full','net','hits','miss','duplicate','unrelated')}
            summary[view][d]['n']=len(rr)
    qualified=all(r['full']==r['n'] if d==0 else r['full']>=.9*r['n'] for v in summary.values() for d,r in v.items())
    (out/'temporal.json').write_text(json.dumps(dict(qualified=qualified,summary=summary,trajectory_summary=pathscores,rows=rows,paths=paths,histories=histories),separators=(',',':')))
    print('qualified',qualified,summary,pathscores)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('home',type=Path);a=p.parse_args();run(a.data,a.home)
