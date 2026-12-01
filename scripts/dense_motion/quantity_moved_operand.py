"""Read the reused collection from a changing physical stock under smooth camera drift."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import center_of_mass, label, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from dense_motion.quantity_density_exam import load_model
from dense_motion.quantity_product_source import PALETTES, peaks
from dense_motion.quantity_step_films import PANELS, film, score, trace


def sequence(raw,shift_at):
    if len(raw)==12:return raw
    return np.concatenate([np.repeat(raw[:1],shift_at,0),np.repeat(raw[-1:],12-shift_at,0)])


def drift(clip,blank,delta):
    shifted=np.broadcast_to(blank,clip.shape).copy()
    for i,(dy,dx) in enumerate(delta):
        y=max(0,dy);x=max(0,dx);h=128-abs(dy);w=128-abs(dx)
        shifted[i,y:y+h,x:x+w]=clip[i,y-dy:y-dy+h,x-dx:x-dx+w]
    return shifted


def centers(heat):
    mask=(heat>=.4)&(maximum_filter(heat,5)==heat)
    cc,n=label(mask,np.ones((3,3)))
    if not n:return np.empty((0,2))
    return np.asarray(center_of_mass(mask,cc,range(1,n+1)))


def change(a,b):
    if not len(a) or not len(b):return len(a)+len(b)
    dist=cdist(a,b)
    # Maximize the number of admissible matches first, then minimize displacement.
    row,col=linear_sum_assignment(np.where(dist<=6,dist,1e5))
    matches=int((dist[row,col]<=6).sum())
    born=len(b)-matches;gone=len(a)-matches
    return -1 if born and gone else born+gone


def aggregate(events):
    sizes=set(events)-{0}
    if not sizes:return 0
    return sizes.pop() if len(sizes)==1 and -1 not in sizes else -1


@torch.inference_mode()
def movement(net,clip,blank):
    def heat(delta):
        signal=np.abs(delta).max(-1).clip(0,48).astype('f')/48
        return net(torch.tensor(signal[:,None])).square()[:,0].numpy()
    frames=clip.astype('i2')
    units=[centers(z) for z in heat(frames-blank)]
    diff=[peaks(z) for z in heat(np.diff(frames,axis=0))]
    return [aggregate([change(a,b) for a,b in zip(units,units[1:])]),aggregate(diff)],len(units[-1])


@torch.inference_mode()
def item(args):
    home,bank,c,k=args
    ident,obs,deck=film(args)
    rng=np.random.default_rng([ident,906])
    blank=np.full((128,128,3),PALETTES[c][0],dtype='u1')
    reads=np.full((4,2,2,2,2,2),-1) # panel,branch,regime,seed,reader,real/twin
    end=np.full((4,2,2,2),-1)
    folder=home/f'quantity-sign-{bank}';source=folder/f'{ident}-sample.npz'
    examples={}
    if not source.exists():return ident,obs,deck,reads,end
    with np.load(source) as z:
        for j in range(4):
            for b in (0,1):
                key=f'p{j}b{b}second'
                if key not in z:continue
                seq=sequence(z[key],int(rng.integers(2,10)))
                start=rng.choice([-4,4],size=2)
                offsets=np.rint(np.linspace(start,-start,12)).astype(int)
                twin=np.repeat(seq[-1:],12,0)
                for regime in (0,1):
                    clips=[drift(clip,blank,offsets) if regime else clip for clip in (seq,twin)]
                    if k==0 and j==0 and b==0:examples[f'r{regime}']=clips[0]
                    for s in (0,1):
                        net=load_model(home/'quantity-high-stock','context',s)
                        for t,clip in enumerate(clips):
                            values,size=movement(net,clip,blank)
                            reads[j,b,regime,s,:,t]=values
                            if t==0:end[j,b,regime,s]=size
    if examples:np.savez_compressed(folder/f'{ident}-action.npz',**examples)
    return ident,obs,deck,reads,end


def run(home,bank):
    if bank==908 and not json.loads((home/'quantity-sign-906/event.json').read_text())['qualified']:return
    dest=home/f'quantity-sign-{bank}';dest.mkdir(exist_ok=True)
    cache=dest/'events.npz'
    if not cache.exists():
        with ProcessPoolExecutor(4) as pool:
            rows=list(pool.map(item,[(home,bank,c,k) for c in range(4) for k in range(6)]))
        ids,obs,decks,reads,finish=map(np.array,zip(*rows))
        np.savez_compressed(cache,ids=ids,obs=obs,decks=decks,reads=reads,finish=finish)
    with np.load(cache) as z:ids,obs,decks,reads,finish=(z[k] for k in ('ids','obs','decks','reads','finish'))
    truth=np.array([[trace(p,a,b)[1],trace(q,a,b)[1]] for a,b,p,q in PANELS])
    accuracy=reads[...,0]==truth[None,:,:,None,None,None]
    quiet=reads[...,1]==0
    results=[]
    for r in (0,1):
        for m in (0,1):
            actual=obs.copy()
            actual[:,:,:,:,3]=reads[:,:,:,r,:,m,0]
            actual[:,:,:,:,5]=finish[:,:,:,r]
            sub=dest/f'r{r}-m{m}';sub.mkdir(exist_ok=True)
            d=score(home,bank,sub,ids,actual,decks)
            rec=accuracy[:,:,:,r,:,m].mean((0,1,2))
            noevent=quiet[:,:,:,r,:,m].mean((0,1,2))
            results.append(dict(regime=r,method=m,answer_pass=d['qualified'],
                qualified=bool(d['qualified'] and rec.min()>=.95 and noevent.min()>=.95),read=rec.tolist(),quiet=noevent.tolist(),
                by_branch=accuracy[:,:,:,r,:,m].mean(0).tolist(),min_joint=np.stack([np.asarray(p['joint'])[:,:,0].min(1) for p in d['panels']]).min(0).tolist()))
    out=dict(qualified=all(row['qualified'] for row in results if row['method']==0),rows=results,layouts=ids.tolist())
    (dest/'event.json').write_text(json.dumps(out,indent=2))
    print('event',bank,out['qualified'],[(row['read'],row['quiet'],row['min_joint']) for row in results],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('banks',type=int,nargs='+');args=p.parse_args()
    for bank in args.banks:run(args.home.resolve(),bank)
