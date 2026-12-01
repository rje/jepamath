"""Compare equal-sized curricula with coupled or independent body size and displacement."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.connector_coat_data import painted_owners
from dense_motion.repaint_factorial_fit import ARMS,LOCK
from dense_motion.group_consistency import correct
from dense_motion.initial_scale_confirmation import choose,multiscale
from dense_motion.motion_evidence_held import changed_masks,locations,window
from dense_motion.native_forecast_groups import pair_features,rows_for
from dense_motion.native_marker_recovery import geometry,readers
from dense_motion.native_motion_forecast import setup
from dense_motion.repaint_scale_displacement import SIZES,owners
from dense_motion.repaint_split_ranking import weighted_points
from dense_motion.repaint_student_score import students
from dense_motion.repaint_weak_regions import film_labels
from dense_motion.sideways_contact_transfer import coatings,render,settings
from dense_motion.three_cap_assembly import Reject



def assignments(panel,c,k):
    return (int(panel==511)+c+k//8+k%2)%2


@torch.inference_mode()
def ordinary_rows(film,truth,home,archive=None,q=None,t=None,*,include_centers=False):
    detectors,limits=setup(home);fitted=students(home/'native-repaint-student')
    keep=window(film);movies=film['movies'];tensor=torch.from_numpy(movies.reshape(-1,128,128,3))
    contrast=np.abs(movies.astype(np.int16)-film['empty']).max(-1)
    for s,(selector,cut,_) in enumerate(detectors):
        scaled,_=choose(selector,cut,tensor[0],film['empty'],keep,s,limits)
        net=fitted[s][0];heat=multiscale(net,tensor) if scaled else net(tensor)[:,0].sigmoid().numpy()
        for w,clip in enumerate(movies):
            masks=[changed_masks(im,film['empty'],keep,locations(h,keep,'centroid',cut)) for im,h in zip(clip,heat[5*w:5*w+5],strict=True)]
            base,weighted=zip(*(weighted_points(group,delta) for group,delta in zip(masks,contrast[w],strict=True)))
            for d in (0,1):
                f=4*d;row=geometry(masks[f],base[f],film['track_masks'][w,f],truth[d,w]);pair=row['pair']
                x=pair_features(base,d,pair)[0]
                y=film_labels(clip[f],film['end_departures' if d else 'departures'][w],masks[f],pair)
                if archive is not None:
                    ref=archive[s,q,t,d,w]
                    np.testing.assert_array_equal(truth[d,w,:,None]==truth[d,w],ref['tr'][:,None]==ref['tr'])
                    for key in ('pair','anchor','ov','area'):np.testing.assert_array_equal(row[key],ref[key])
                    np.testing.assert_array_equal(y,ref['y']);np.testing.assert_array_equal(x,ref['single_forecast'][0])
                weighted_x=x.copy()
                weighted_x[:,1:9]=pair_features(weighted,d,pair,match_positions=base)[0][:,1:9]
                assert np.isfinite(weighted_x).all()
                row['native_x']=x;row['x']=weighted_x;row['y']=y
                if include_centers:
                    row['centers']=base[f]
                yield s,d,w,row


@torch.inference_mode()
def extract(film,truth,home,cutoffs,archive,q,t):
    heads,_=readers(home);flags=np.ones((2,2),bool);examples=[[],[]]
    for s,d,w,row in ordinary_rows(film,truth,home,archive,q,t):
        x,y=row['x'],row['y']
        edge=heads[s](torch.from_numpy(x)).numpy()>cutoffs[s]
        flags[s]&=[correct(row,edge),correct(row,np.where(np.isfinite(y),y==0,edge))]
        examples[s].append((x,(1-y).astype('f')))
    return flags,examples


def save_layout(root,panel,c,k):
    torch.set_num_threads(1)
    ident=panel*1000000+c*200000+k*1000;home=root.parent
    dest=root/str(panel)/f'{ident}.npz';reject=dest.with_suffix('.rejected')
    if dest.exists() or reject.exists():return
    swapped=assignments(panel,c,k);native=(k//2+c)%2;n=3+(k//4+c)%2
    paint,coats=settings(101+c,k,n,False),coatings(ident,c,k,False)
    refs=[rows_for(home/v/str(panel)/f'{ident}.pkl.gz') for v in ('repaint-weak-grouping','repaint-shared-threshold')]
    if any(ref is None for ref in refs):
        reject.write_text('Unverified original filmed grouping');return
    # Slots 0/1 are diagonals, 2/3 exchange their movement distances, 4 is shared strong.
    slots=[0,1,2,3,4] if swapped else [0,1,4]
    evidence={(v,s):[] for v in slots for s in (0,1)};flags=np.ones((5,2,2,2),bool)
    witness=None;cuts=readers(home)[1]
    try:
        for q,t in np.ndindex(2,2):
            diagonal={};changed=False
            for v in slots:
                i=native if v==4 else v%2
                coeff=.96 if v==4 else (.48 if v<2 else .48*SIZES[1-i]/SIZES[i])
                renderer=partial(render,sign=t,strength=coeff,early_rotation=True,geometry_scale=SIZES[i])
                film=renderer(ident,c,k,n,paint,coats[q]);movies=film['movies']
                if v<2:diagonal[i]=movies.copy()
                if v in (2,3):
                    np.testing.assert_array_equal(movies[:,:3],diagonal[i][:,:3])
                    np.testing.assert_array_equal(movies[0],diagonal[i][0])
                    changed|=not np.array_equal(movies[1:,3:],diagonal[i][1:,3:])
                truth=owners(film)
                if truth is None:truth=painted_owners(film,ident,c,k,paint,coats[q],renderer)
                if (truth<0).any():raise Reject('Unverified removal')
                rel=truth[...,None]==truth[...,None,:]
                np.testing.assert_array_equal(rel[0],rel[1])
                if witness is None:witness=rel
                np.testing.assert_array_equal(rel,witness)
                ref=refs[int(v==4)] if v==4 or v==native else None
                hit,ex=extract(film,truth,home,cuts if v==4 else (0.,0.),ref,q,t)
                flags[v,:,q]&=hit
                for s in (0,1):evidence[v,s].extend(ex[s])
            if swapped:assert changed
    except Reject as exc:
        reject.write_text(str(exc));return
    with np.load(home/'repaint-foreground-coverage'/str(panel)/dest.name) as previous:
        np.testing.assert_array_equal(flags[[native,4],:,:,0],previous['flags'][...,3])
    packed=dict(flags=flags[[native,4]],swapped=swapped)
    for (v,s),rows in evidence.items():
        x,y=map(np.concatenate,zip(*rows));packed[f'x{v}{s}']=x;packed[f'y{v}{s}']=y
    tmp=dest.with_suffix('.tmp.npz');np.savez_compressed(tmp,**packed);tmp.replace(dest)


def collect(root,pilot):
    for panel in (509,511):
        (root/str(panel)).mkdir(parents=True,exist_ok=True)
        ranks=(0,1) if pilot and panel==509 else ([] if pilot else range(24))
        with ProcessPoolExecutor(12) as pool:
            jobs=[pool.submit(save_layout,root,panel,c,k) for c in range(4) for k in ranks]
            for job in jobs:job.result()
    if pilot:
        n=sum((root/'509'/f'{509000000+c*200000+k*1000}.npz').exists() for c,k in np.ndindex(4,2))
        (root/'pilot.json').write_text(json.dumps({'verified':n,'qualifies':n==8})+'\n')
        return n==8
    return True


def prepare(root):
    upload=root/'upload';upload.mkdir(exist_ok=True)
    blocks={(s,a):[] for s,a in np.ndindex(2,2)}
    quality={};ok=True;gains=[]
    for panel in (509,511):
        active=np.zeros(2,int);counts=np.zeros((2,2,3,3),int);swap=np.zeros((4,2),int)
        complete=np.zeros((2,2,2,2),int)
        for c,k in np.ndindex(4,24):
            p=root/str(panel)/f'{panel*1000000+c*200000+k*1000}.npz'
            if not p.is_file():
                assert p.with_suffix('.rejected').exists();continue
            with np.load(p) as z:
                switched=int(z['swapped']);swap[c,switched]+=1
                complete+=z['flags'];schedule=((0,1,4),(2,3,4) if switched else (0,1,4))
                for s in (0,1):
                    slots=[];labs=np.zeros((2,3,3),int)
                    for a,order in enumerate(schedule):
                        arm=[]
                        for j,v in enumerate(order):
                            x,y=z[f'x{v}{s}'],z[f'y{v}{s}'];good=np.isfinite(y)
                            labs[a,j]=[(y==1).sum(),(y==0).sum(),len(y)]
                            arm.append((x[good],y[good]))
                        slots.append(arm)
                    if not (labs[...,:2].sum(-1)>0).all():continue
                    for a in (0,1):blocks[s,a].extend(slots[a])
                    active[s]+=1;counts[s]+=labs
        ok &= bool((active>=90).all() and (counts[...,:2].sum(-1)/counts[...,2].clip(1)>=.95).all())
        gains.append(complete[0,:,1,1]-complete[0,:,1,0])
        quality[panel]=dict(eligible=active.tolist(),switched=swap.tolist(),counts=counts.tolist(),complete=complete.tolist())
    pooled=sum(np.asarray(q['counts']) for q in quality.values())
    ok &= bool((pooled[...,:2]>=1000).all() and (np.mean(gains,axis=0)>=6).all())
    # Each arm samples the same layouts and slot labels, including the same strong movie.
    digests={}
    for (s,a),slots in blocks.items():
        x,y=map(np.concatenate,zip(*slots));count=np.asarray([len(v[1]) for v in slots])
        table=np.zeros((len(count),count.max()),int)
        for j,(start,n) in enumerate(zip(count.cumsum()-count,count)):table[j,:n]=np.arange(start,start+n)
        p=upload/f'{s}-{ARMS[a]}.npz';np.savez_compressed(p,x=x,y=y,table=table,count=count)
        digests[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    if ok:Path(__file__).with_name(LOCK).write_text(json.dumps(digests,indent=2)+'\n')
    (root/'quality.json').write_text(json.dumps(dict(qualifies=ok,banks=quality,gains=np.asarray(gains).tolist(),
                  count_order=['join','split','candidate']),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    a=p.parse_args()
    if collect(a.root,True):
        collect(a.root,False);prepare(a.root)
