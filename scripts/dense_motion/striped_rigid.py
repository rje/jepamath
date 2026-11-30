"""A visible band changes a moving solid's surface, while a removed band changes membership."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import label
from dense_motion.split_glimpses import refine
from dense_motion.three_covers import window,load,partition,hidden,FrozenModels
from inventory_static.render import scene, Reject,box_tokens,hopper_px,episode,RustBackend,jepamath_engine,downsample
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe

ARMS=('plain','stripe','loose')


def build(sid,c,rank,intervention=False,removal=False,challenge=None,residents=0):
    rng=np.random.default_rng(sid)
    b=scene(sid,c);tray=b.scene.box
    color=((.95,.54,.12,1.),(.26,.90,.55,1.))[rank%2]
    band_color=tray.color
    axis=np.eye(2)[(rank//2+c)%2];cross=axis[::-1]
    ctr=rng.uniform(-.035,.035,2)
    radius=rng.uniform(.012,.018);thick=rng.uniform(.012,.017)
    band=rng.uniform(.0045,.0105)
    part=axis*radius+cross*thick; middle=axis*band+cross*thick
    full=axis*(2*radius+band)+cross*thick
    shift=cross*rng.uniform(.018,.030)
    drift=axis*rng.uniform(.015,.022)
    data=dict(box=box_tokens(b))
    data['hopper'],data['ring']=hopper_px(b,128,8);keep=window(data)
    def spec(xy,dim,paint,top=.009,h=.009,angle=0.):
        return (xy,dim,paint,top,h,angle)
    def parts(kind,t):
        origin=ctr+t*shift
        if kind=='plain':return [spec(origin,full,color)]
        delta=axis*(radius+band)+(t*drift if kind=='loose' else 0.)
        caps=[spec(origin+sg*delta,part,color) for sg in (-1,1)]
        return caps+([spec(origin,middle,band_color if kind=='stripe' else color)] if kind!='loose' else [])
    fixed=[]
    if residents:
        bounds=np.asarray(tray.inner_size)/2
        sweep=(np.minimum(ctr,ctr+2*shift)-full-abs(drift)-.007,
               np.maximum(ctr,ctr+2*shift)+full+abs(drift)+.007)
        for j in range(residents):
            dim=rng.uniform(.011,.017,2)
            for _ in range(250):
                xy=rng.uniform(-bounds+dim+.012,bounds-dim-.012)
                if np.all(xy+dim>sweep[0]) and np.all(xy-dim<sweep[1]):continue
                if any(np.all(abs(xy-f[0])<dim+f[1]+.01) for f in fixed):continue
                break
            else:raise Reject('resident packing')
            fixed.append(spec(xy,dim,color))
    def render(settings, include_fixed=True):
        engines=[]
        for row in settings:
            item=(fixed+row) if include_fixed else row
            ep=episode(b,'striped body',[(np.asarray(tray.center)+p,.02,'box') for p,*_ in item])
            objs=[]
            for o,(_,sz,paint,z,h,angle) in zip(ep.objects,item,strict=True):
                objs.append(o.model_copy(update=dict(shape='box',size=(*sz,h),color=paint,start_quat=(np.cos(angle/2),0.,0.,np.sin(angle/2)),start_pos=(*o.start_pos[:2],tray.wall_thickness+z))))
            engines.append(RustBackend(ep.model_copy(update={'objects':objs}),None).eng)
        return downsample(jepamath_engine.render_batch(engines)[0],128)
    stages=np.linspace(0,1,5)
    settings=[parts(kind,t) for kind in ARMS for t in stages]
    aux=render([[],[spec(ctr,full+.012,(.31,.38,.43,1.),.034,.003)]]+[parts('same',t) for t in stages]+[parts('loose',0)[j:j+1] for j in range(2)])
    imgs=render(settings).reshape(3,5,128,128,3)
    tiled=aux[2:7]
    delta=int(abs(tiled.astype(np.int16)-imgs[0]).max())
    silhouette=lambda im:abs(im.astype(np.int16)-aux[0]).max(-1)>10
    if delta>8 or not np.array_equal(silhouette(tiled),silhouette(imgs[0])):
        raise Reject('uniform assembly silhouette or appearance differs')
    imgs[0]=tiled
    data['uniform_delta']=delta
    exposed=np.max(abs(imgs.astype(np.int16)-aux[0]),axis=-1)>10
    if (exposed & ~keep).any():raise Reject('outside tray')
    caps=np.max(abs(imgs[2,0].astype(np.int16)-aux[-2:]),axis=-1)>10
    if (caps.sum((1,2))<12).any() or (caps.sum(0)>1).any():raise Reject('loose cap visibility')
    if intervention:
        rotation=0.
        if challenge in ('rotation','large_rotation'):
            angles=(25.,40.) if challenge=='rotation' else (55.,75.)
            rotation=rng.choice([-1,1])*np.deg2rad(rng.uniform(*angles))
        settings=[]
        for kind in ('stripe','loose'):
            for t in stages:
                center=ctr+2*t*shift
                phase=max(0.,2*t-1)
                theta=rotation*phase
                rotate=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
                delta=axis*(radius+band)+(phase*drift if kind=='loose' else 0.)
                pieces=[]
                for j,sg in enumerate((-1,1)):
                    xy=center+sg*(rotate@delta)
                    if challenge=='stationary' and kind=='loose' and t>.5:
                        if j==rank%2:
                            xy=ctr+shift+sg*axis*(radius+band)
                        else:
                            xy=xy+sg*phase*drift
                    pieces.append(spec(xy,part,color,angle=theta))
                if kind=='stripe':
                    pieces.append(spec(center,middle,band_color,angle=theta))
                settings.append(pieces)
        sequences=render(settings).reshape(2,5,128,128,3)
        if not np.array_equal(sequences[:,0],imgs[1:,0]):
            raise Reject('intervention initial RGB differs')
        if ((abs(sequences.astype(np.int16)-aux[0]).max(-1)>10) & ~keep).any():
            raise Reject('intervention outside visible tray')
        data['intervention']=sequences
    if residents:
        removed=render([fixed[:j]+fixed[j+1:] for j in range(residents)]+[[]],include_fixed=False)
        masks=abs(aux[0].astype(np.int16)-removed[:-1]).max(-1)>10
        union=abs(aux[0].astype(np.int16)-removed[-1]).max(-1)>10
        if (masks.sum((1,2))<12).any() or (masks.sum(0)>1).any() or (masks & ~keep).any() or not np.array_equal(masks.any(0),union):
            raise Reject('resident removal evidence')
        change=(abs(imgs.astype(np.int16)-aux[0]).max(-1)>10).any((0,1))
        closed=abs(aux[1].astype(np.int16)-aux[0]).max(-1)>10
        if (masks & (change|closed)).any():raise Reject('resident exposed throughout')
        data['resident_masks']=masks
    if removal:
        data['future_after_one']=np.stack([aux[0],aux[-2+rank%2]])
    return dict(**data,images=imgs,closed=aux[1],empty=aux[0],loose_masks=caps)


def color_core(im,closed):
    change=abs(im.astype(np.int16)-closed).max(-1)>10
    y,x=np.where(change)
    med=np.median(im[y.min():y.max()+1,x.min():x.max()+1].reshape(-1,3),axis=0)
    return abs(im.astype(float)-med).max(-1)>20, change,med


def spacing(im,med,keep):
    mask=(abs(im.astype(float)-med).max(-1)>20)&keep
    lab,_=label(mask,np.ones((3,3),bool))
    ids=np.flatnonzero(np.bincount(lab.ravel())[1:]>=8)+1
    if len(ids)!=2:return np.nan
    return np.linalg.norm(np.mean(np.argwhere(lab==ids[0]),axis=0)-np.mean(np.argwhere(lab==ids[1]),axis=0))


@torch.inference_mode()
def cache(root,c,extra):
    home=root.parent
    names=('wide','near') if extra else ('thin',)
    nets={(s,a):load(home/('thin-motion' if a=='thin' else 'near-pair-fit'),s,a) for s in (0,1) for a in names}
    model=FrozenModels(home); ws=np.load(home/'stock-invariance/results/directions.npz')
    dest=root/f'cell-{c}';dest.mkdir(exist_ok=True,parents=True)
    rows=[];rejections=Counter();out={}
    for rank in range(16):
        if extra:
            sid=json.loads((dest/'manifest.json').read_text())['ids'][rank]
            z=dict(np.load(dest/f'{sid}.npz'))
        else:
            for at in range(500):
                sid=396000000+c*200000+rank*1000+at
                try:z=build(sid,c,rank);break
                except Reject as e:rejections[str(e)]+=1
            else:raise RuntimeError((c,rank,rejections))
            rows.append(sid);np.savez_compressed(dest/f'{sid}.npz',**z)
        ims=z['images'][:,0]
        cues=[color_core(v,z['closed']) for v in ims]
        keep=window(z)
        if not extra:
            temporal=[]
            for k in (1,2):
                med=cues[k][2]
                gap=[spacing(z['images'][k,t],med,keep) for t in (0,-1)]
                temporal.append(gap)
            out.setdefault('spacing',[]).append(temporal)
        for (s,a),net in nets.items():
            raw=[partition(v,keep)[0] for v in net(torch.from_numpy(ims.copy())).numpy()]
            prop=[m[(m&ch).sum((1,2))>=.5*m.sum((1,2))] for m,(_,ch,_) in zip(raw,cues,strict=True)]
            for mode,rr in [('native',prop),('split',[refine(m,u[0]) for m,u in zip(prop,cues,strict=True)])]:
                v=np.stack([x.sum(0) for x in hidden(ims,z,s,model,regions=rr)])@ws[f'resize{s}']
                out.setdefault(f'{s}_{a}_{mode}',[]).append(np.stack(([len(m) for m in rr],v),axis=1))
    if not extra:(dest/'manifest.json').write_text(json.dumps(dict(ids=rows,rejected=dict(rejections)))+'\n')
    np.savez_compressed(root/f'{"extra" if extra else "native"}-{c}.npz',**out)


def summary(root,extra):
    data={}
    for c in range(4):
        with np.load(root/f'{"extra" if extra else "native"}-{c}.npz') as z:
            for k,v in z.items():data.setdefault(k,[]).extend(v)
    d={};rd=draws(4,16,396199)
    for k,x in data.items():
        x=np.array(x)
        if k=='spacing':
            diff=x[:,:,1]-x[:,:,0];ok=np.isfinite(diff)
            hit=np.stack([diff[:,0]<=2,diff[:,1]>2],axis=1)&ok
            d[k]=dict(coverage=describe(ok.all(1),rd),joint=describe(hit.all(1),rd))
            continue
        hit=abs(x-np.array([1,1,2])[None,:,None])<.5
        d[k]={m:{**{n:describe(hit[:,j,i],rd) for j,n in enumerate(ARMS)},'joint':describe(hit[:,1:,i].all(1),rd)} for i,m in enumerate(('tally','quantity'))}
    (root/('extra-summary.json' if extra else 'summary.json')).write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--extra',action='store_true')
    a=p.parse_args()
    if a.cell is None:summary(a.root,a.extra)
    else:cache(a.root,a.cell,a.extra)
