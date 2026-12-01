"""Produce and decode settled photographs of individual removals in a fixed arrangement."""
from pathlib import Path
import argparse,json
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt,binary_dilation
from dense_motion.quantity_pulse_movies import backgrounds,scene,frame


def movie(rng,bgs,k):
    empty=bgs[rng.integers(len(bgs))].copy()
    sprites=scene(rng,empty,k);home,ids=frame(empty,sprites)
    order=list(range(k))
    if k:order.extend(rng.choice(k,min(k,2),replace=False).tolist())
    order.append(-1);rng.shuffle(order);clip=[home]
    for target in order:
        if target<0:
            direction=rng.choice([-7,-5,5,7],size=2)
            away=frame(np.roll(empty,direction,axis=(0,1)),sprites)[0]
        else:away=frame(empty,[s for j,s in enumerate(sprites) if j!=target])[0]
        drift=rng.integers(-2,3,size=3)
        clip.extend([(away.astype('i2')+drift).clip(0,255).astype('u1'),home])
    return np.stack(clip),empty,ids,order


def decode_regions(clip,empty):
    home=clip[0].astype('i2');foreground=abs(home-empty).max(-1)>4
    regions=[];admitted=[]
    for i in range(1,len(clip)-1):
        if np.array_equal(clip[i],clip[0]) or not np.array_equal(clip[i+1],clip[0]):continue
        delta=home-clip[i]
        reg=foreground&(abs(delta-np.median(delta,axis=(0,1))).max(-1)>4)
        if not reg.any():continue
        admitted.append(i)
        for j,old in enumerate(regions):
            if (reg&old).sum()>=.5*min(reg.sum(),old.sum()):
                regions[j]=old|reg;break
        else:regions.append(reg)
    return regions,admitted


def decode(clip,empty):
    regions,admitted=decode_regions(clip,empty)
    points=[]
    for reg in regions:
        depth=distance_transform_edt(reg)[::4,::4]
        if depth.max()>0:points.append(list(map(int,np.unravel_index(depth.argmax(),depth.shape))))
    return points,admitted


def run(package,out):
    bgs=backgrounds(package);out.mkdir(exist_ok=True,parents=True);draws=[]
    for j,seed in enumerate((37138,89301)):
        rng=np.random.default_rng(seed);rows=[]
        for i,k in enumerate([6+n%5 for n in range(30)]+[0]*6+[1,2,3,4,5]*2):
            clip,empty,ids,order=movie(rng,bgs,k);pts,events=decode(clip,empty)
            hits=[int(ids[4*y,4*x]) for y,x in pts]
            touch=any((binary_dilation(ids==v)&(ids>0)&(ids!=v)).any() for v in range(1,k+1))
            rows.append(dict(k=k,points=pts,hits=hits,complete=sorted(hits)==list(range(1,k+1)),touch=touch,
                             duplicates=len([v for v in hits if v])-len(set(hits)-{0}),
                             background_accepted=2*order.index(-1)+1 in events))
            if i==3:
                ims=[Image.fromarray(im).resize((384,288),Image.Resampling.NEAREST) for im in clip]
                ims[0].save(out/f'removal-{j}.gif',save_all=True,append_images=ims[1:],duration=400,loop=0)
                poster=ims[0].copy();d=ImageDraw.Draw(poster)
                for y,x in pts:d.ellipse((12*x-6,12*y-6,12*x+6,12*y+6),outline='yellow',width=2)
                poster.save(out/f'removal-{j}.png')
        def metric(rr):return [sum(r['complete'] for r in rr),len(rr)]
        scores=dict(crowded=metric(rows[:30]),contact=metric([r for r in rows[:30] if r['touch']]),
                    empty=metric(rows[30:36]),sparse=metric(rows[36:]),repeats=metric([r for r in rows if r['k']]),
                    duplicates=sum(r['duplicates'] for r in rows),background=sum(r['background_accepted'] for r in rows))
        draws.append(dict(seed=seed,scores=scores,rows=rows))
    ok=all(s['crowded'][0]>=27 and s['empty'][0]==6 and s['duplicates']==0 and s['background']==0 for s in (d['scores'] for d in draws))
    (out/'removal.json').write_text(json.dumps(dict(qualified=ok,draws=draws),indent=2))
    print(ok,[d['scores'] for d in draws])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('package',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    run(a.package,a.out)
