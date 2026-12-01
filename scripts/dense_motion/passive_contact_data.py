"""Collect untouched weak-motion inputs separately from active contact teaching movies."""
import argparse,gzip,hashlib,json,pickle
from pathlib import Path
import numpy as np
import torch

from dense_motion.two_weak_probes import film,settings,coatings,networks,record,pair_up
from dense_motion.motion_evidence_held import Reject,window,changed_masks,locations,pairs_from_masks
from dense_motion.direct_connection_held import raw_track
from dense_motion.gap_variation_data import patch_features
from dense_motion.precise_center_fit import LocalCenter
from dense_motion.precise_center_data import crops
from dense_motion.local_contact import requested_pixels,film as touch
from dense_motion.connector_coat_data import painted_owners
from dense_motion.localized_probes import tracks,read
from dense_motion.contact_teacher import labels


def fixed_film(ident,c,rank,n,paint,coat,edit=False,*,sign):
    return film(ident,c,rank,n,paint,coat,True,moving=1,sign=sign)


def associate(a,b):
    hit=np.zeros((len(a['pair']),len(b['pair'])),bool)
    for direction in (1,-1):
        hit|=(abs(a['pos'][:,None]-b['pos'][None,:,::direction])<.0001).all((2,3))
    hit&=a['ok'][:,0,None]&b['ok'][None,:,0]
    return hit&(hit.sum(0)==1)[None]&(hit.sum(1)==1)[:,None]


def distance_features(dist,visible):
    if not len(dist):return np.empty((0,6))
    first=dist[np.arange(len(dist)),visible.argmax(1)]
    return np.column_stack((np.where(visible,dist-first[:,None],0),np.where(visible.any(1),first,0)))


@torch.inference_mode()
def collect(root,panel,c,fold,only_rank=None,renderer=None,cap_reserved=None,coat_reserved=None,marker_readout=None,include_direction=False,select_marker=None,training_layouts=None,clean_transfer=False,single_forecast=False):
    from functools import partial
    renderer=renderer or fixed_film
    h=root.parent;nets=networks(h);models=[]
    for s in (0,1):
        net=LocalCenter()
        net.load_state_dict(torch.load(h/'precise-centers-505/results'/f'{s}-fractional-8000.pt',map_location='cpu',weights_only=True))
        models.append(net.eval())
    train=panel in (509,511,512) if training_layouts is None else training_layouts
    for rank in (range(fold,24 if train else 16,2) if only_rank is None else (only_rank,)):
        ident=panel*1000000+c*200000+rank*1000;dest=root/f'{ident}.pkl.gz'
        if dest.exists():continue
        n=3+(rank//4+c)%2
        paint=settings(c+101,rank,n,not train if cap_reserved is None else cap_reserved)
        co=coatings(ident,c,rank,not train if coat_reserved is None else coat_reserved)
        try:
            clips={(q,t):renderer(ident,c,rank,n,paint,co[q],sign=t) for q,t in np.ndindex(2,2)}
        except Reject as exc:
            (root/f'{ident}.rejected').write_text(str(exc));continue
        rows={};bases={};pixels={};starts={};choices={}
        for q in (0,1):
            origin_image=clips[q,0]['movies'][0,0]
            starts[q]=hashlib.sha256(origin_image.tobytes()).hexdigest()
            if train:
                try:reference=touch(ident,c,rank,n,paint,co[q],True)
                except Reject as exc:
                    (root/f'{ident}.rejected').write_text(str(exc));break
                np.testing.assert_array_equal(reference['movies'][0,0],origin_image)
            try:
                truth=np.array([painted_owners(clips[q,t],ident,c,rank,paint,co[q],partial(renderer,sign=t)) for t in (0,1)])
            except Reject as exc:
                (root/f'{ident}.rejected').write_text(str(exc));break
            by={}
            for t in (0,1):
                z=clips[q,t];np.testing.assert_array_equal(z['movies'][:,0],np.broadcast_to(origin_image,z['movies'][:,0].shape))
                frames=z['movies'].reshape(-1,128,128,3);keep=window(z)
                for s,(mark,cut,appearance) in enumerate(nets):
                    obs=torch.from_numpy(frames)
                    readout=marker_readout
                    if select_marker is not None:
                        use,measurement=select_marker(mark,cut,obs[0],z['empty'],keep,s)
                        if (s,q) in choices:assert choices[s,q]==(use,measurement)
                        choices[s,q]=(use,measurement)
                        if not use:readout=None
                    heat=mark(obs)[:,0].sigmoid().numpy() if readout is None else readout(mark,obs)
                    positions=[];masks=[];offsets=[];patches=[];origins=[]
                    for hmap,im in zip(heat,frames):
                        marks=locations(hmap,keep,'centroid',cut)
                        ms=changed_masks(im,z['empty'],keep,marks);masks.append(ms);offsets.append(len(patches));pts=[]
                        for mu,origin,img in crops(im,z['empty'],ms):
                            pts.append(mu);origins.append(origin);patches.append(img)
                        positions.append(np.array(pts).reshape(-1,2))
                    if t==0:
                        bases[s,q]=positions[0];pixels[s,q]=requested_pixels(masks[0],locations(heat[0],keep,'centroid',cut))
                    else:np.testing.assert_array_equal(bases[s,q],positions[0])
                    centers=np.array(origins,dtype=float).reshape(-1,2)
                    if patches:
                        stack=torch.from_numpy(np.stack(patches));centers+=torch.cat([models[s](part) for part in stack.split(256)]).numpy()
                    for d in (0,1):
                        order=np.arange(len(frames)).reshape(-1,5)[:,::(-1 if d else 1)]
                        vz=z if not d else dict(z,movies=z['movies'][:,::-1].copy(),departures=z['end_departures'],cap_masks=z['track_masks'][:,-1])
                        seq=[masks[i] for i in order.ravel()]
                        for w,(num,pairs,x,initial,y,_,ms) in enumerate(pairs_from_masks(vz,seq,return_masks=True)):
                            raw,av=raw_track(vz,w,pairs,x,initial,ms);x=np.asarray(x,np.float32).reshape(-1,9,4,3)
                            pair=np.asarray(pairs,int).reshape(-1,2);enc,app=patch_features(appearance,raw,av,x)
                            tr=truth[t,d,w].copy()
                            if (truth[:,:,w]!=tr).any() or len(set(tr))!=len(vz['departures'][w]):tr[:]=-1
                            v=record(pair,x,ms,vz['cap_masks'][w],tr,np.asarray(y),app,d)
                            if single_forecast:
                                from dense_motion.native_forecast_groups import pair_features
                                v['single_forecast']=pair_features(positions[5*w:5*w+5],d,pair)
                            track=tracks(pair,x,[positions[i] for i in order[w]],[offsets[i] for i in order[w]],d)
                            idx=track['indices'];xy=track['native'].copy()
                            if len(centers):xy=np.where((idx>=0)[...,None],centers[idx],xy)
                            refined=np.linalg.norm(xy[:,:,0]-xy[:,:,1],axis=-1)
                            if include_direction:
                                v.update(native_xy=track['native'],refined_xy=xy)
                            a=dict(v,dist=refined)
                            features=np.column_stack((enc[:,:96],distance_features(v['dist'],v['ok']),
                                distance_features(refined,v['ok']),v['ok'])).astype(np.float32)
                            by[s,t,d,w]=(v,a,features)
            for (s,t,d,w),(v,a,feat) in by.items():
                ov,oa,other=by[s,1-t,0,w]
                hit=associate(v,ov);i,j=np.where(hit);twin=feat.copy();twin[i]=other[j]
                obs=np.column_stack(((twin+feat)*.5,abs(twin-feat),hit.any(1))).astype(np.float32)
                mid=bases[s,q];index=np.full((len(feat),2),-1,int)
                if len(mid):
                    eq=(abs(v['pos'][:,:,None]-mid)<.0001).all(-1)
                    index=np.where((eq.sum(2)==1)&v['ok'][:,:1],eq.argmax(2),-1)
                # Contact labels can be looked up only later and only for aligned ordinary start nodes.
                keep={k:v[k] for k in ('n','pair','area','ov','anchor','tr','y','app','known','target')}
                for name,clip,alt in [('native',v,ov),('fractional',a,oa)]:
                    single,valid,paired,matched=pair_up(clip,alt)
                    keep[name]=(single,valid,paired,matched)
                if include_direction:
                    from dense_motion.opposed_turn_features import transverse_features
                    keep['direction']=transverse_features(v,ov,i,j)
                if single_forecast:keep['single_forecast']=v['single_forecast']
                if clean_transfer:
                    from dense_motion.constant_area_native import encode
                    keep['clean_transfer']=encode(v,ov,i,j)
                rows[s,q,t,d,w]=dict(**keep,x=obs,start=index)
        else:
            tmp=dest.with_suffix('.tmp')
            payload=dict(rows=rows,pixels=pixels,starts=starts)
            if select_marker is not None:payload['scale_choices']=choices
            with gzip.open(tmp,'wb',compresslevel=1) as f:pickle.dump(payload,f,protocol=5)
            tmp.replace(dest);print(c,rank,ident,flush=True)


def accepted_contacts(passive,contact,cuts,sign,s,q,w,r):
    one=contact[s,q,w,sign];other=contact[s,q,w,-sign]
    np.testing.assert_array_equal(passive['pixels'][s,q],one['positions'])
    np.testing.assert_array_equal(one['positions'],other['positions'])
    pair,pred,take=labels(one['response'],cuts[str(s)]);_,second,b=labels(other['response'],cuts[str(s)])
    pred=np.where(take,pred,second);take|=b
    matrix=np.full((len(one['positions']),)*2,np.nan)
    i,j=pair[take].T;matrix[i,j]=matrix[j,i]=pred[take]
    i,j=r['start'].T;aligned=(i>=0)&(j>=0)&(i!=j);y=np.full(len(i),np.nan)
    y[aligned]=matrix[i[aligned],j[aligned]]
    use=np.isfinite(y)&np.isfinite(r['y'])
    return y,use


def prepare(root,panel=509,*,pair_keys=None):
    active=root.parent/f'contact-training-{panel}';pilot=root.parent/'contact-unscreened-507'
    held=root.parent/'contact-unscreened-508'
    assert all(json.loads((held/'first-calibrated.json').read_text())['gates'].values())
    assert all(json.loads((held/'repeat.json').read_text())['gates'].values())
    cuts=json.loads((pilot/'first-cuts.json').read_text())['all']
    banks={s:dict(x=[],y=[],ids=[],coat=[]) for s in (0,1)};skipped=[]
    for p in sorted(root.glob(f'{panel}*.pkl.gz')):
        ident=int(p.name.split('.')[0]);cell,rem=divmod(ident-panel*1000000,200000);rank=rem//1000
        cp=active/p.name
        if not cp.exists():
            assert (active/f'{ident}.rejected').exists()
            skipped.append(ident);continue
        passive=read(p);_,contact=read(cp);sign=(-1,1)[(rank+cell)%2]
        for (s,q,t,d,w),r in passive['rows'].items():
            y,use=accepted_contacts(passive,contact,cuts,sign,s,q,w,r)
            bank=banks[s]
            if pair_keys is not None:
                ordered=np.sort(r['start'][use],axis=1)
                meta=np.full((len(ordered),7),[ident,q,t,d,w,0,0],dtype=np.int64)
                meta[:,5:]=ordered
                bank.setdefault('pair_keys',[]).append(meta)
            bank['x'].append(r['x'][use]);bank['y'].append(np.stack((y[use],1-r['y'][use]),axis=1))
            bank['ids'].extend([ident]*int(use.sum()));bank['coat'].extend([q]*int(use.sum()))
    residual=list(root.glob(f'{panel}*.rejected'));assert len(list(root.glob(f'{panel}*.pkl.gz')))+len(residual)==96
    dest=root/'upload';dest.mkdir(exist_ok=True);quality={}
    for s,bank in banks.items():
        x=np.concatenate(bank['x']);y=np.concatenate(bank['y']);ids=np.array(bank['ids']);q=np.array(bank['coat'])
        unique=np.unique(ids);counts=np.bincount(y[:,0].astype(int),minlength=2)
        metric=dict(layouts=len(unique),counts=counts.tolist(),agreement=float((y[:,0]==y[:,1]).mean()))
        metric['qualified']=bool(np.isfinite(x).all() and len(unique)>=90 and counts.min()>=100 and metric['agreement']>=.95)
        quality[s]=metric
        perm=y[:,0].copy();rng=np.random.default_rng(509641+s)
        for ident in unique:
            for coat in (0,1):
                ix=np.flatnonzero((ids==ident)&(q==coat));perm[ix]=rng.permutation(perm[ix])
        labels3=np.column_stack((y,perm)).astype(np.float32);count=np.array([(ids==i).sum() for i in unique])
        table=np.zeros((len(count),max(count)),np.int32)
        for k,i in enumerate(unique):table[k,:count[k]]=np.flatnonzero(ids==i)
        if pair_keys is None:
            np.savez_compressed(dest/f'{s}.npz',x=x,y=labels3,count=count,table=table)
        else:
            with np.load(dest/f'{s}.npz') as locked:
                for key,val in [('x',x),('y',labels3),('count',count),('table',table)]:
                    np.testing.assert_array_equal(locked[key],val)
            metadata=np.concatenate(bank['pair_keys'])
            np.testing.assert_array_equal(metadata[:,0],ids)
            np.save(pair_keys/f'{panel}-{s}.npy',metadata)
    if pair_keys is not None:return
    (root/'quality.json').write_text(json.dumps(dict(seeds=quality,no_contact=skipped,unrenderable=[p.stem for p in residual]),indent=2)+'\n')
    if all(z['qualified'] for z in quality.values()):
        lock={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.glob('*.npz'))}
        (Path(__file__).with_name('contact-passive-lock.json') if panel==509 else root/'bank-lock.json').write_text(json.dumps(lock,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--panel',type=int,choices=(509,510,511,512,513))
    p.add_argument('--cell',type=int);p.add_argument('--fold',type=int)
    a=p.parse_args();a.root.mkdir(exist_ok=True)
    if a.cell is None:prepare(a.root,a.panel or 509)
    else:collect(a.root,a.panel,a.cell,a.fold)
