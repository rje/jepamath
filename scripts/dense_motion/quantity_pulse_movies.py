"""Independently perturb each member of a crowded arrangement on a real empty tabletop."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import label,distance_transform_edt,binary_dilation

HEIGHT,WIDTH=96,128
SHIFTS=np.array([(y,x) for y in range(-9,10) for x in range(-9,10) if 0<max(abs(y),abs(x))<=9])


def backgrounds(package):
    with np.load(package) as f:return f['scenes'][:,:,0].reshape(-1,HEIGHT,WIDTH,3)


def shape(rng,h,w,color):
    y,x=np.mgrid[-1:1:complex(h),-1:1:complex(w)]
    kind=int(rng.integers(4))
    field=(x*x+y*y,abs(x)**4+abs(y)**4,abs(x)+abs(y),abs(x*.8+y*.15)**2+abs(y)**4)[kind]
    mask=field<=1
    surface=rng.normal(0,1.4,(h,w))+3*np.sin(x*rng.uniform(3,10)+y*3)-4*x-3*y
    texture=(color+surface[:,:,None]).clip(0,255).astype('u1')
    return mask,texture


def scene(rng,empty,k):
    # Pair some adjacent objects and vary size independently of how many appear.
    sprites=[];occupied=np.zeros((HEIGHT,WIDTH),bool)
    cy,cx=rng.integers(41,57),rng.integers(48,81)
    for i in range(k):
        h,w=rng.integers(11,26,size=2)
        for attempt in range(300):
            if i%3==1 and attempt<100:
                py,px,pm,_=sprites[-1]
                y=int(py+pm.shape[0]/2+rng.integers(-5,6)-h/2)
                x=int(px+pm.shape[1]-rng.integers(2,8))
            else:
                y=int(cy+rng.normal(0,18)-h/2);x=int(cx+rng.normal(0,23)-w/2)
            y=int(np.clip(y,10,HEIGHT-h-10));x=int(np.clip(x,10,WIDTH-w-10))
            if i%3==0:
                col=empty[y+h//2,x+w//2].astype(float)+rng.choice([-1.,1.])*rng.uniform(8,23)
            else:col=rng.uniform(25,231,3)
            mask,tex=shape(rng,h,w,col)
            occ=occupied[y:y+h,x:x+w]
            if (occ&mask).sum()/mask.sum()<.22:break
        sprites.append((y,x,mask,tex));occ|=mask
    return sprites


def frame(bg,sprites,which=-1,shift=(0,0)):
    img=bg.copy();ids=np.zeros(img.shape[:2],'u1')
    for i,(y,x,m,tex) in enumerate(sprites):
        if i==which:y+=shift[0];x+=shift[1]
        h,w=m.shape;img[y:y+h,x:x+w][m]=tex[m];ids[y:y+h,x:x+w][m]=i+1
    return img,ids


def movie(rng,bgs,k,repeat=True,scenery=True):
    empty=bgs[rng.integers(len(bgs))].copy()
    sprites=scene(rng,empty,k);home,ids=frame(empty,sprites)
    order=list(range(k))
    if k and repeat:order.extend(rng.choice(k,size=min(2,k),replace=False).tolist())
    if scenery:order.append(-1)
    rng.shuffle(order);frames=[home]
    for target in order:
        direction=SHIFTS[rng.integers(len(SHIFTS))]
        while max(abs(direction))<4:direction=SHIFTS[rng.integers(len(SHIFTS))]
        if target<0:away=frame(np.roll(empty,direction,axis=(0,1)),sprites)[0]
        else:away=frame(empty,sprites,target,direction)[0]
        frames.extend([away,home])
    return np.stack(frames),empty,ids,order


def origin(home,away,empty):
    base=home.astype('i2');other=away.astype('i2')
    foreground=abs(base-empty).max(-1)>4
    changed=abs(other-base).max(-1)>4
    ys,xs=np.where(changed&foreground)
    if len(ys)<5:return None
    # Estimate the translation using original foreground pixels which actually changed.
    stride=max(1,len(ys)//96);y,x=ys[::stride],xs[::stride]
    dy,dx=SHIFTS.T
    yy=y+dy[:,None];xx=x+dx[:,None]
    inside=(yy>=0)&(yy<HEIGHT)&(xx>=0)&(xx<WIDTH)
    match=abs(other[yy.clip(0,HEIGHT-1),xx.clip(0,WIDTH-1)]-base[y,x]).max(-1)<=2
    votes=(inside&match).sum(1);winner=votes.argmax()
    if votes[winner]<max(4,.23*len(y)):return None
    dy,dx=SHIFTS[winner]
    transported=np.roll(other,(-dy,-dx),axis=(0,1))
    supported=foreground&(abs(transported-base).max(-1)<=2)
    if dy>0:supported[-dy:]=False
    if dy<0:supported[:-dy]=False
    if dx>0:supported[:,-dx:]=False
    if dx<0:supported[:,:-dx]=False
    components,n=label(supported,np.ones((3,3)))
    if not n:return None
    scores=np.bincount(components[changed&supported],minlength=n+1);scores[0]=0
    if scores.max()<5:return None
    return components==scores.argmax()


def decode(clip,empty):
    home=clip[0];regions=[]
    # Frame departures are inferred from pixels. Duplicate observations share a source region.
    for i in range(1,len(clip)-1):
        if np.array_equal(clip[i],home) or not np.array_equal(clip[i+1],home):continue
        reg=origin(home,clip[i],empty)
        if reg is None:continue
        for j,old in enumerate(regions):
            if (old&reg).sum()>=.5*min(old.sum(),reg.sum()):
                regions[j]=old|reg;break
        else:regions.append(reg)
    points=[]
    for region in regions:
        depth=distance_transform_edt(region)[::4,::4]
        if depth.max()>0:points.append([int(v) for v in np.unravel_index(depth.argmax(),depth.shape)])
    return points


def assess(clip,empty,ids,order):
    points=decode(clip,empty)
    labels=[int(ids[y*4,x*4]) for y,x in points]
    k=len(set(order)-{-1})
    complete=sorted(labels)==list(range(1,k+1))
    touch=any((binary_dilation(ids==v)&(ids>0)&(ids!=v)).any() for v in range(1,k+1))
    return dict(k=k,points=points,ids=labels,complete=complete,touch=touch,
                repeated=len([v for v in order if v>=0])>k)
