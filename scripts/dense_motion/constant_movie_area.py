"""A secondary rendering in which every ordinary movie has exactly the same color histogram."""
import argparse,hashlib,itertools,json
from functools import partial
from pathlib import Path

import numpy as np
from scipy import ndimage

from dense_motion.localized_probes import read
from dense_motion.sideways_contact_transfer import coatings,render,settings

BG=np.array([37,49,55],np.uint8)
INK=np.array([228,211,160],np.uint8)


class InvalidMovie(Exception):
    pass


def draw(positions,shape_n):
    im=np.broadcast_to(BG,(256,256,3)).copy();height=8;width=8 if shape_n==3 else 6
    for cy,cx in positions:
        y,x=int(cy)-height//2,int(cx)-width//2
        if y<0 or x<0 or y+height>256 or x+width>256:raise InvalidMovie('clipped')
        im[y:y+height,x:x+width]=INK
    return im


def detect(im):
    mask=abs(im.astype(np.int16)-BG).max(-1)>10
    labels,num=ndimage.label(mask,structure=np.ones((3,3),bool))
    if not num:return np.empty((0,2)),labels
    pts=ndimage.center_of_mass(mask,labels,list(range(1,num+1)))
    return np.array(pts),labels


def tracking(points):
    n=len(points[0]);perms=np.array(list(itertools.permutations(range(n))))
    track=[points[0]]
    for frame in points[1:]:
        seq=frame[perms];cost=((seq-track[-1])**2).sum((1,2))
        track.append(seq[cost.argmin()])
    return np.array(track)


def project(masks):
    pts=[]
    for m in masks:
        yy,xx=np.where(m)
        if not len(yy):raise InvalidMovie('empty cap footprint')
        pts.append([yy.mean(),xx.mean()])
    return np.rint(2*np.array(pts)).astype(int)


def layout(home,panel,cell,rank,example=False,*,method='distance',observations=False,renderer=render,independent_witness=False):
    n=3+(rank//4+cell)%2;ident=panel*1000000+cell*200000+rank*1000
    sources={509:'selected-lesson',511:'stopping',522:'removal',523:'order'}
    reserved=panel not in (509,511)
    bank=None if independent_witness or panel not in sources else read(home/f'{sources[panel]}-{panel}-lateral'/f'{ident}.pkl.gz')
    paint=settings(101+cell,rank,n,reserved);coat=coatings(ident,cell,rank,reserved)[1]
    native_start=None
    movies=[];tracks=[];truths=[];swaps=frames=0
    for t in (0,1):
        f=renderer(ident,cell,rank,n,paint,coat,sign=t)
        start=hashlib.sha256(f['movies'][0,0].tobytes()).hexdigest()
        if native_start is not None:assert start==native_start
        native_start=start
        if bank is None:
            from dense_motion.connector_coat_data import painted_owners
            witness=painted_owners(f,ident,cell,rank,paint,coat,partial(renderer,sign=t))
            if (witness<0).any() or not np.array_equal(witness[0],witness[1]):raise InvalidMovie('unverified native removal')
        else:
            assert start==bank['starts'][1]
        turn=[];turn_tracks=[];turn_truth=[]
        for w,clip in enumerate(f['track_masks']):
            pos=[project(m) for m in clip]
            rendered=np.stack([draw(v,n) for v in pos]);seen=[];refs=[]
            for img,xy in zip(rendered,pos):
                pts,labels=detect(img)
                if len(pts)!=n or (labels>0).sum()!=192:raise InvalidMovie('touch or overlap')
                assert (img[labels>0]==INK).all() and (img[labels==0]==BG).all()
                ids=labels[xy[:,0],xy[:,1]]-1
                assert sorted(ids.tolist())==list(range(n))
                refs.append(pts[ids]);seen.append(pts)
            observed=tracking(seen);order=np.linalg.norm(seen[0][:,None]-refs[0][None,:],axis=2).argmin(1)
            swaps+=int(np.any(observed!=np.array(refs)[:,order],axis=(1,2)).sum());frames+=len(observed)
            original=witness[0,w] if bank is None else bank['rows'][0,1,t,0,w]['tr']
            if (original<0).any():raise InvalidMovie('unverified departure')
            retained=[]
            for act in sorted(set(original)):
                after=draw(pos[0][original!=act],n)
                retained.append(np.any(rendered[0]!=after,axis=2))
            _,initial=detect(rendered[0])
            gone=np.array([[delta[initial==i+1].mean()>=.5 for delta in retained] for i in range(n)])
            assert (gone.sum(1)==1).all()
            truth=gone.argmax(1)
            np.testing.assert_array_equal(truth[:,None]==truth,original[order,None]==original[None,order])
            turn.append(rendered);turn_tracks.append(observed);turn_truth.append(truth)
        movies.append(turn);tracks.append(turn_tracks);truths.append(turn_truth)
    movies=np.array(movies);tracks=np.array(tracks);truth=np.array(truths)
    np.testing.assert_array_equal(truth[0],truth[1])
    np.testing.assert_array_equal(movies[:,:,0],np.broadcast_to(movies[0,0,0],movies[:,:,0].shape))
    signatures={hashlib.sha256(movies[:,w].tobytes()).hexdigest() for w in range(movies.shape[1])}
    scores=[]
    for i,j in itertools.combinations(range(n),2):
        vector=tracks[:,:,:,i]-tracks[:,:,:,j]
        if method=='transverse':
            start=vector[0,0,0]
            normal=np.array([-start[1],start[0]])/np.linalg.norm(start)
            score=np.abs((vector-vector[:,:,:1]).mean(0)@normal).max(1)
        else:
            dist=np.linalg.norm(vector,axis=-1)
            score=np.abs((dist-dist[:,:,:1]).mean(0)).max(1)
        joined=truth[0,:,i]==truth[0,:,j]
        if joined.all() or not joined.any():continue
        diff=score[~joined,None]-score[None,joined]
        scores.append(float((diff>0).mean()+.5*(diff==0).mean()))
    assert scores
    stats=dict(ident=ident,parts=n,worlds=movies.shape[1],distinct=len(signatures),score=float(np.mean(scores)),pairs=len(scores),
               swapped_frames=swaps,frames=frames)
    if observations:return stats,tracks,truth[0],hashlib.sha256(movies[0,0,0].tobytes()).hexdigest()
    return (stats,movies,truth) if example else stats


def collect(root,panel,cell,method='distance'):
    out=[];ranks=8 if panel==522 else 16
    for rank in range(ranks):
        try:out.append(layout(root.parent,panel,cell,rank,method=method))
        except InvalidMovie as e:out.append(dict(rejected=str(e),ident=panel*1000000+cell*200000+rank*1000))
    (root/f'{panel}-{cell}.json').write_text(json.dumps(out,indent=2)+'\n')


def assess(root,panel,method='distance'):
    rows=sum((json.loads((root/f'{panel}-{c}.json').read_text()) for c in range(4)),[])
    ok=[v for v in rows if 'rejected' not in v];distinct=sum(v['distinct'] for v in ok);worlds=sum(v['worlds'] for v in ok)
    passed=len(ok)>=(30 if panel==522 else 61) and worlds>0 and distinct/worlds>=.9
    stats={}
    for n in (3,4):
        v=np.array([r['score'] for r in ok if r['parts']==n])
        if not len(v):stats[n]=dict(layouts=0);passed=False;continue
        boot=np.random.default_rng([panel,n]).integers(len(v),size=(10000,len(v)))
        stats[n]=dict(layouts=len(v),discrimination=[float(v.mean()),*np.quantile(v[boot].mean(1),[.025,.975]).tolist()])
        passed &= v.mean()>=.75 and stats[n]['discrimination'][1]>.5
    if method=='transverse':
        reference=root.parent/'constant-movie-area'
        baseline=sum((json.loads((reference/f'{panel}-{c}.json').read_text()) for c in range(4)),[])
        assert [r['ident'] for r in rows]==[r['ident'] for r in baseline]
        assert [r.get('rejected') for r in rows]==[r.get('rejected') for r in baseline]
        base={r['ident']:r for r in baseline if 'score' in r}
        for n in (3,4):
            v=np.array([r['score']-base[r['ident']]['score'] for r in ok if r['parts']==n])
            if not len(v):continue
            boot=np.random.default_rng([panel,n]).integers(len(v),size=(10000,len(v)))
            cmp=[float(v.mean()),*np.quantile(v[boot].mean(1),[.025,.975]).tolist()]
            stats[n]['gain_over_distance']=cmp
            passed &= cmp[0]>=.1 and cmp[1]>0
    out=dict(panel=panel,method=method,attempted=len(rows),verified=len(ok),distinct=distinct,worlds=worlds,stats=stats,
             swapped_frames=sum(v['swapped_frames'] for v in ok),frames=sum(v['frames'] for v in ok),
             rejected=[v for v in rows if 'rejected' in v],qualifies=bool(passed))
    (root/f'{panel}.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('panel',type=int,choices=(522,523));p.add_argument('--cell',type=int);p.add_argument('--method',choices=('distance','transverse'),default='distance');a=p.parse_args()
    if a.cell is None:assess(a.root,a.panel,a.method)
    else:collect(a.root,a.panel,a.cell,a.method)
