"""Can a visually selected local intervention reveal a physical partition?"""
import argparse,gzip,json,pickle
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from dense_motion.two_weak_probes import settings,coatings,networks,components
from dense_motion.motion_evidence_held import build_chain,window,Reject,locations,changed_masks,center
from dense_motion.connector_coat_data import painted_owners,label_graph
from dense_motion.precise_center_data import mark_assignment
from dense_motion.rigid_track_tails import frame_info
from dense_motion.marked_lift import diff


def film(ident,c,rank,n,paint,coat,edit=False,*,action=(-1,1)):
    return build_chain(ident,c,rank,(.85,1.15)[(rank//2+c)%2],True,n,
        graph=('bend','branch')[(rank+c)%2] if n==4 else None,
        paint_override=paint,link_paint=coat,cap_evidence=True,end_departures=True,
        contact=action,require_cap_visibility=not edit)


def requested_pixels(regions,marks):
    pick=mark_assignment(marks,regions);points=[]
    for i,mask in enumerate(regions):
        pix=np.argwhere(mask);origin=pick.get(i,pix.mean(0))
        points.append(pix[np.linalg.norm(pix-origin,axis=1).argmin()])
    return np.array(points,int).reshape(-1,2)


def respond(im,after,regions):
    changed=diff(after,im)
    return (regions&changed).sum((1,2))/regions.sum((1,2))


def partition(response,cut):
    r=response>cut
    shared=r&r.T&r.diagonal()[:,None]&r.diagonal()[None,:]
    pair=np.transpose(np.triu_indices(len(r),1));join=shared[pair[:,0],pair[:,1]]
    return pair,join,components(len(r),pair[join])[0]


def scenes(ident,c,rank,n,paint,coats,first_draw=False):
    films={};middle={}
    for q,coat in enumerate(coats):
        z=film(ident,c,rank,n,paint,coat,edit=first_draw);films[q]=z;im=z['movies'][0,0]
        assert (z['movies']==im).all()
        for i in range(n):
            for sign in (-1,1):
                probe=film(ident,c,rank,n,paint,coat,edit=first_draw,action=(i,sign))
                assert (probe['movies'][:,[0,4]]==im).all()
                middle[q,i,sign]=probe['movies'][:,2].copy()
    return films,middle


@torch.inference_mode()
def collect(root,panel,c,fold,first_draw=False,only_rank=None,*,marker_readout=None,select_marker=None):
    nets=networks(root.parent);slots={507:8,508:16,509:24,511:24,512:24}[panel];reserved=panel==508
    for rank in (range(fold,slots,2) if only_rank is None else (only_rank,)):
        prefix=panel*1000000+c*200000+rank*1000
        if any(root.glob(f'{str(prefix)[:-3]}???.pkl.gz')) or (root/f'{prefix}.rejected').exists():continue
        n=3+(rank//4+c)%2;paint=settings(c+101,rank,n,reserved);rejects=Counter()
        for at in range(1000):
            ident=panel*1000000+c*200000+rank*1000+at
            co=coatings(ident,c,rank,reserved)
            try:films,middle=scenes(ident,c,rank,n,paint,co,first_draw);break
            except Reject as err:
                rejects[str(err)]+=1
                if first_draw:
                    (root/f'{ident}.rejected').write_text(str(err));break
        else:
            (root/f'{prefix}.rejected').write_text(json.dumps(dict(rejects)))
            continue
        if first_draw and rejects:continue
        rows={}
        truth=np.array([painted_owners(films[q],ident,c,rank,paint,co[q],film) for q in (0,1)])
        for q,z in films.items():
            im=z['movies'][0,0];keep=window(z)
            for s,(net,cut,_) in enumerate(nets):
                frame=torch.from_numpy(im)
                enlarged=select_marker is not None and select_marker(net,cut,frame,z['empty'],keep,s)[0]
                h=marker_readout(net,frame[None])[0] if enlarged else net(frame[None])[0,0].sigmoid().numpy()
                marks=locations(h,keep,'centroid',cut);ms=changed_masks(im,z['empty'],keep,marks)
                pix=requested_pixels(ms,marks);N=len(ms)
                for w,caps in enumerate(z['cap_masks']):
                    tr=truth[q,0,w].copy()
                    if (truth[:,:,w]!=tr).any() or len(set(tr))!=len(z['departures'][w]):tr[:]=-1
                    # Only the simulated actuator uses this per-pixel map to return a film.
                    contact=caps[:,pix[:,0],pix[:,1]].T
                    if not first_draw:assert (contact.sum(1)<=1).all()
                    hit=np.where(contact.sum(1)==1,contact.argmax(1),-1)
                    _,owner=frame_info(ms,caps)
                    ys,xs=np.array([center(m) for m in caps]).T
                    anchor=np.where(ms[:,ys,xs],np.arange(N)[:,None],-1).max(0,initial=-1)
                    ov=(ms[:,None]&caps).sum((2,3))
                    for sign in (-1,1):
                        delivered=[im if i<0 else middle[q,i,sign][w] for i in hit]
                        responses=np.asarray([respond(im,after,ms) for after in delivered]).reshape(N,N)
                        rows[s,q,w,sign]=dict(response=responses,tr=tr,hit=hit,owner=owner,n=n,
                            anchor=anchor,ov=ov,area=caps.sum((1,2)),positions=pix)
        dest=root/f'{ident}.pkl.gz';tmp=dest.with_suffix('.tmp')
        with gzip.open(tmp,'wb') as f:pickle.dump((dict(rejects),rows),f,protocol=5)
        tmp.replace(dest);print(c,rank,ident,flush=True)


def witnessed(r):
    hit,owner,tr=r['hit'],r['owner'],r['tr']
    valid=(hit[:,None]>=0)&(owner[None,:]>=0)&(tr>=0).all()
    pair=tr[hit][:,None]==tr[owner][None,:]
    return valid,pair


def calibrate(data):
    cuts={}
    for s in (0,1):
        neg=[]
        for _,rows in data:
            for (seed,_,_,_),r in rows.items():
                if seed!=s:continue
                valid,shared=witnessed(r)
                neg.extend(r['response'][valid&~shared])
        cuts[str(s)]=float(np.quantile(neg,.95,method='higher'))
    return cuts


def assess(root,panel,first_draw=False,calibration=None):
    data=[];rejects=Counter()
    for p in sorted(root.glob(f'{panel}*.pkl.gz')):
        with gzip.open(p,'rb') as f:bad,rows=pickle.load(f)
        rejects.update(bad);data.append((int(p.name.split('.')[0]),rows))
    N=32 if panel==507 else 64;failed=sorted(root.glob(f'{panel}*.rejected'))
    assert len(data)+len(failed)==N
    cell=lambda i:(i-panel*1000000)//200000
    if first_draw:
        if calibration=='first' and panel==507:
            folds=[calibrate([(i,r) for i,r in data if cell(i)!=c]) for c in range(4)]
            (root/'first-cuts.json').write_text(json.dumps(dict(held_camera=folds,all=calibrate(data)),indent=2)+'\n')
        else:
            cuts_file=(root.parent/'contact-unscreened-507/first-cuts.json') if calibration=='first' else (root.parent/'local-contact-507/cuts.json')
            frozen=json.loads(cuts_file.read_text())
            folds=frozen['held_camera'] if panel==507 else [frozen['all']]*4
    elif panel==507:
        folds=[calibrate([(i,r) for i,r in data if cell(i)!=c]) for c in range(4)]
        (root/'cuts.json').write_text(json.dumps(dict(held_camera=folds,all=calibrate(data)),indent=2)+'\n')
    else:
        folds=[json.loads((root.parent/'local-contact-507/cuts.json').read_text())['all']]*4
    samples={};stats={};verified=[]
    for ident,rows in data:
        verified.append(all((r['tr']>=0).all() for r in rows.values()));obs={}
        for (s,q,w,sign),r in rows.items():
            k=f'{s}_{q}';ss=stats.setdefault(k,np.zeros(9,int));cut=folds[cell(ident)][str(s)]
            resp=r['response'];tr=r['tr'];n=len(resp);hit=r['hit']
            valid,shared=witnessed(r);pred=resp>cut
            ss+=np.array([n,(hit>=0).sum(),len(set(hit[hit>=0])),r['n'],(valid&shared).sum(),
                          (valid&shared&pred).sum(),(valid&~shared).sum(),(valid&~shared&pred).sum(),1])
            measures=[]
            for a in (resp,np.zeros_like(resp)):
                pair,join,count=partition(a,cut)
                exact=count==len(set(tr)) and (tr>=0).all()
                labels=label_graph(n,pair,join,r['anchor'],r['ov'],r['area'],tr)
                perm=np.arange(n)[::-1];rp,rj,rc=partition(a[perm][:,perm],cut)
                np.testing.assert_equal(rc,count)
                np.testing.assert_equal(set(map(tuple,np.sort(perm[rp[rj]],axis=1))),set(map(tuple,pair[join])))
                measures.extend([bool(exact and labels),bool(exact)])
            obs.setdefault(k,[]).append(measures)
        for k,v in obs.items():samples.setdefault(k,[]).append([*np.all(v,axis=0),*np.mean(v,axis=0)])
    for p in failed:
        rejects[p.read_text()]+=1;verified.append(False)
        for v in samples.values():v.append([0.]*8)
    boot=np.random.default_rng(panel).integers(N,size=(10000,N))
    def interval(v):
        return [float(v.mean()),*np.quantile(v[boot].mean(1),[.025,.975]).tolist()]
    result={};gates={}
    for k,x in samples.items():
        v=np.array(x);ss=stats[k]
        result[k]=dict(complete=int(v[:,0].sum()),stationary=int(v[:,2].sum()),count_only=int(v[:,1].sum()),
            complete_interval=interval(v[:,0]),gain=interval(v[:,0]-v[:,2]),per_world=interval(v[:,4]),
            distinct_coverage=ss[2]/ss[3],touch_hit=ss[1]/max(1,ss[0]),actions=ss[0]/ss[8],
            response_sensitivity=ss[5]/ss[4],response_false=ss[7]/ss[6],support=ss.tolist())
    for s in (0,1):
        a,b=[result[f'{s}_{q}'] for q in (0,1)]
        gates[s]=bool(np.mean(verified)>=.95 and min(a['distinct_coverage'],b['distinct_coverage'])>=.85 and
            min(a['complete'],b['complete'])>=.75*N and b['complete']-b['stationary']>=.25*N)
    (root/('first-calibrated.json' if calibration=='first' else 'final.json')).write_text(json.dumps(dict(layouts=N,unrenderable=len(failed),verified=sum(verified),rejected=dict(rejects),systems=result,gates=gates),indent=2)+'\n')
    np.savez_compressed(root/('first-calibrated-layouts.npz' if calibration=='first' else 'layouts.npz'),ids=[i for i,_ in data]+[int(p.stem) for p in failed],**{k:np.array(v) for k,v in samples.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--panel',type=int,required=True)
    p.add_argument('--cell',type=int);p.add_argument('--fold',type=int)
    p.add_argument('--only-rank',type=int);p.add_argument('--first-draw',action='store_true');p.add_argument('--calibration',choices=['first','selected'],default='selected');a=p.parse_args();a.root.mkdir(exist_ok=True)
    if a.cell is None:assess(a.root,a.panel,a.first_draw,a.calibration)
    else:collect(a.root,a.panel,a.cell,a.fold,a.first_draw,a.only_rank)
