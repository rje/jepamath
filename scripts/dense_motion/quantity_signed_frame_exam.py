"""Evaluate learned signed arrivals, hidden intermediate acquisitions and integrated counts."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import maximum_filter
from dense_motion.quantity_real_insert_source import read
from dense_motion.quantity_real_vote_exam import labels
from dense_motion.quantity_real_vote_fit import peaks
from dense_motion.quantity_temporal_real_units import residual,trajectories
from dense_motion.quantity_signed_frame_fit import SignedReader


def scores(points,lo,hi,ml,mh):
    entering=hi-lo;leaving=lo-hi;good=[];bad=0
    for sign,y,x in points:
        m,wanted=(mh,entering) if sign==1 else (ml,leaving)
        item=int(m[2+20*y,2+20*x])
        if item in wanted:good.append((sign,item))
        else:bad+=1
    hits=len(set(good));stock=len(entering)+len(leaving)
    delta=sum(p[0] for p in points)
    return dict(votes=delta,full=hits==len(points)==stock,net=delta==len(entering)-len(leaving),
                hits=hits,missed=stock-hits,duplicate=len(good)-hits,unrelated=bad,points=points)


def tint(im):return (im.astype('i2')+np.array([8,-5,11])).clip(0,255).astype('u1')


def heatmap_points(net,a,b,ref,support):
    result=[]
    for maps,valid in zip(net(a,b,ref).numpy(),support):
        points=[]
        for sign,logit in zip((1,-1),maps):
            points.extend([[sign,y,x] for y,x in peaks(np.where(valid,logit,-np.inf))])
        result.append(points)
    return result


@torch.inference_mode()
def study(data,manifest,nets,predict=heatmap_points):
    paths=np.array(trajectories());rows=[];histories=[]
    width=len(nets)
    for record in manifest:
        files=[data/p for p in record['frames']];rgb=[read(f) for f in files];m=[labels(f) for f in files]
        seen=[set(np.unique(v)) for v in m];assert [len(v-seen[0]) for v in seen]==list(range(11))
        keys=[(k,end,old,(not old) if end==k else False) for k in range(11)
              for end in range(max(0,k-2),min(11,k+3)) for old in (False,True)]
        cache={}
        for start in range(0,len(keys),16):
            chunk=keys[start:start+16]
            before=np.stack([tint(rgb[k]) if sh else rgb[k] for k,_,sh,_ in chunk])
            after=np.stack([tint(rgb[end]) if sh else rgb[end] for _,end,_,sh in chunk])
            support=np.stack([maximum_filter(residual(b,a),3)[::4,::4]>=12 for a,b in zip(before,after)])
            a,b,ref=[torch.tensor(z).permute(0,3,1,2).float()/255 for z in (before,after,rgb[0][None])]
            batch_points=[predict(net,a,b,ref.expand_as(a),support) for net in nets]
            for j,(k,end,old,new) in enumerate(chunk):
                predictions=[scores(points[j],seen[k],seen[end],m[k],m[end]) for points in batch_points]
                cache[k,end,old,new]=predictions
                if not old:rows.append(dict(group=record['group'],k=k,end=end,d=end-k,models=predictions))
        for path in paths:
            count=np.zeros(width,int);full=np.ones(width,bool);allsets=np.ones(width,bool);shift=False
            for k,end in zip(path,path[1:]):
                next_shift=(not shift) if k==end else False
                preds=cache[k,end,shift,next_shift];shift=next_shift
                count+=np.array([q['votes'] for q in preds]);full&=count==end;allsets&=np.array([q['full'] for q in preds])
            histories.append(dict(group=record['group'],end=int(path[-1]),final=(count==path[-1]).tolist(),whole=full.tolist(),sets=allsets.tolist()))
    views={};history={}
    for v in ('top','bottom'):
        rv=[r for r in rows if r['group'].split('/')[2]==v];views[v]={}
        h=[r for r in histories if r['group'].split('/')[2]==v]
        history[v]=dict(n=len(h),**{key:np.sum([r[key] for r in h],axis=0).tolist() for key in ('final','whole','sets')})
        for d in range(-2,3):
            rr=[r for r in rv if r['d']==d]
            views[v][str(d)]=dict(n=len(rr),**{key:np.sum([[q[key] for q in r['models']] for r in rr],axis=0).tolist()
                                               for key in ('votes','hits','missed','duplicate','unrelated','net','full')})
    return dict(views=views,histories=history,rows=rows)


def run(data,home):
    torch.set_num_threads(1);out=home/'quantity-signed-frames';nets=[]
    for s in (0,1):
        for arm in ('aligned','shuffled'):
            n=SignedReader().eval()
            n.load_state_dict(torch.load(out/'results'/f'{s}-{arm}.pt',map_location='cpu',weights_only=True));nets.append(n)
    table=json.loads((home/'quantity-real-stock/verified-table-files.json').read_text())
    dev=study(data,[r for r in table if r['split']=='validation'],nets)
    def passes(view,seed):
        v=dev['views'][view];h=dev['histories'][view]
        gains=[(v[k]['full'][seed]-v[k]['full'][seed+1])/v[k]['n'] for k in ('-2','-1','1','2')]
        return (all(v[k]['full'][seed]>=.9*v[k]['n'] for k in ('-2','-1','1','2')) and
                v['0']['full'][seed]==v['0']['n'] and np.mean(gains)>=.1 and
                h['final'][seed]>=.9*h['n'] and h['whole'][seed]>=.8*h['n'])
    ok=all(passes(v,i) for v in ('top','bottom') for i in (0,2))
    report=dict(qualified=ok,order=['aligned0','shuffled0','aligned1','shuffled1'],development=dev)
    if ok:
        floor=json.loads((home/'quantity-real-insertions/source.json').read_text())
        report['floor']=study(data,[r for r in floor if r['group'].startswith('ARID20/floor/')],[nets[0],nets[2]])
    (out/'exam.json').write_text(json.dumps(report,separators=(',',':')))
    print('qualified',ok,'whole sets',{v:{d:r['full'] for d,r in s.items()} for v,s in dev['views'].items()},dev['histories'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('home',type=Path);a=p.parse_args();run(a.data,a.home)
