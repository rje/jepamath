"""Compare three- and four-part chains using the same training-free grouping policy."""
import argparse,json
from collections import Counter
from itertools import product
from pathlib import Path
import numpy as np
import torch
from dense_motion.three_cap_assembly import scene,box_tokens,hopper_px,rotation,window,render_rows,load,partition,Reject
from dense_motion.covered_assemblies import model,BindingModel,patches,patch_scores,batch_scores,candidates,components

ARMS=('start','reference','mixed')


def build_chain(ident,c,rank,scale,touching,n,*,nudge=None,graph=None,expansion=None,nudge_scale=1.,cap_evidence=False,paired_five=False,paint_override=None,track_evidence=False,link_paint=None,link_evidence=False,end_departures=False,require_cap_visibility=True,steady_phase=False,turn_scale=1.,all_departures=False,contact=None,lateral_nudge=0,oblique_angle=0.,early_rotation=False,more_poses=False,capture_high=False,chain_arrangement=None,fold_clearance=False,individual_link_evidence=False,record_positions=False,reverse_last_release=False,release_bend=None,isolated_cap_masks=False):
    if oblique_angle and (lateral_nudge or not np.isfinite(oblique_angle) or abs(oblique_angle)>=90):
        raise ValueError('oblique angle must be between -90 and 90 degrees')
    if (lateral_nudge or oblique_angle) and (lateral_nudge not in (-1,0,1) or not nudge or expansion is not None or contact is not None):
        raise ValueError('lateral nudge requires an independently moving ordinary assembly')
    if release_bend is not None and (release_bend not in ('common','opposed') or reverse_last_release
                                     or chain_arrangement is None or not lateral_nudge or steady_phase):
        raise ValueError('Release bends require lateral paired-chain movies on the ordinary phase schedule')
    if reverse_last_release and (chain_arrangement is None or not lateral_nudge):
        raise ValueError('Reversing the final release requires a lateral paired-chain movie')
    if contact is not None:
        target,side=contact
        if target not in range(-1,n) or side not in (-1,1) or not touching or expansion is not None:
            raise ValueError("contact requires a touching assembly and a valid actuator target")
        nudge=False;turn_scale=0.
    if nudge is None:nudge=touching
    rng=np.random.default_rng(ident);b=scene(ident,c);tray=b.scene.box
    meta={'box':box_tokens(b),'hopper':hopper_px(b,128,8)[0]};keep=window(meta)
    radius=rng.uniform(.0095,.013)*scale;thick=rng.uniform(.010,.014)*scale
    slots=4 if paired_five else 3
    gaps=rng.uniform(.022,.029,slots)*scale;step=np.minimum(.45*gaps,rng.uniform(.012,.017,slots)*scale)
    if paired_five:
        if n not in (4,5) or graph is not None or expansion is not None:raise ValueError('paired four/five straight chains')
        take=slice(rank%2,rank%2+3) if n==4 else slice(None)
        gaps=gaps[take];step=step[take]
    elif n not in (3,4):raise ValueError('expected three or four caps')
    if n==3:
        offset=rank%2;gaps=gaps[offset:offset+2];step=step[offset:offset+2]
    theta=rng.uniform(0,2*np.pi);turn=rng.choice((-1,1))*np.deg2rad(rng.uniform(25,40))
    movement=rotation(rng.uniform(0,2*np.pi))[:,0]*rng.uniform(.019,.031)
    center=rng.uniform(-.018,.018,2);paint=((.95,.54,.12,1.),(.26,.90,.55,1.))[(rank+c)%2]
    if paint_override is not None:paint=paint_override
    coats=np.broadcast_to(np.asarray(paint),(n,4))
    connector=tray.color if link_paint is None else link_paint
    if expansion is not None:
        if n!=4 or not touching or graph is not None:raise ValueError('expansion study requires a touching four-cap chain')
        if expansion not in ('reference','weak','matched'):raise ValueError(expansion)
        travel=rng.uniform(.018,.030)*scale;weights=rng.uniform(.8,1.2,3)
    edge_paths=[];edge_masks=[]
    parents=np.arange(n-1)
    if graph is not None:
        if n!=4 or graph not in ('straight','bend','branch'):raise ValueError((n,graph))
        thick=radius
        directions=np.array([[1.,0.],[1.,0.],[1.,0.]])
        if graph!='straight':
            directions[2]=[0.,(-1.)**rank]
            if graph=='branch':parents[2]=1
    if fold_clearance and chain_arrangement is None:raise ValueError('fold clearance requires a paired chain arrangement')
    if chain_arrangement is not None:
        if chain_arrangement not in ('open','folded') or n!=4 or graph!='bend':
            raise ValueError('paired arrangements require a four-cap bent chain')
        gaps=gaps*np.array([1.15,.80,1.15])
        if fold_clearance:
            gaps+=max(0.,.014*scale+.96*max(step[0],step[2])-gaps[1])
        if chain_arrangement=='folded':
            directions=np.array([[1.,0.],[0.,(-1.)**rank],[-1.,0.]])
    limits=np.asarray(tray.inner_size)/2-.004;height=.009*scale;empty=render_rows(b,[[]],height)[0]
    if capture_high:
        meta["empty_high"]=render_rows(b,[[]],height,output_size=256)[0]
        high_movies=[]
    isolated_masks=[]
    movies=[];departures=[];material=[];cap_masks=[];track_masks=[];without_links=[];final_removals=[];pose_lifts=[]
    individual_views=[]
    recorded_positions=[]
    if individual_link_evidence and not touching:
        raise ValueError('Individual connector evidence expects two halves per link')
    times=np.linspace(0,4,9) if more_poses else range(5)
    num_frames=len(times)
    for bits in product((0,1),repeat=n-1):
        owner=[0];groups=1
        for parent,separate in zip(parents,bits,strict=True):
            owner.append(groups if separate else owner[parent]);groups+=separate
        stages=[];without=[];endpoints=[];middle_lifts=[]
        steps=step*nudge_scale
        if expansion is not None:
            divisor={'reference':2.,'weak':3.,'matched':float(np.dot(weights,bits))}[expansion]
            steps=travel*weights/(divisor if divisor>0 else 1.)
        for time in times:
            phase=time/4 if steady_phase else max(time/2-1,0)
            rotation_phase=time/4 if early_rotation else phase
            ang=theta+rotation_phase*turn*turn_scale;axis=rotation(ang)[:,0]
            lens=2*radius+gaps+nudge*np.array(bits)*steps*phase
            d=np.r_[0,np.cumsum(lens)];points=center+time/4*movement+(d-d.mean())[:,None]*axis
            if expansion is not None:
                points=center+time/4*movement+(d-d[-1]/2)[:,None]*axis
                endpoints.append(points[[0,-1]].copy())
            angles=np.full(n-1,ang);axes=np.broadcast_to(axis,(n-1,2))
            if graph is not None:
                axes=directions@rotation(ang).T;angles=np.arctan2(axes[:,1],axes[:,0])
                base=np.zeros((n,2))
                for i,parent in enumerate(parents):base[i+1]=base[parent]+lens[i]*axes[i]
                points=center+time/4*movement+(base-base.mean(0))
            if (lateral_nudge or oblique_angle) and phase and any(bits):
                radial=(np.asarray(bits)*steps*phase)[:,None]*axes
                perpendicular=radial[:,[1,0]]*[-1,1]
                if oblique_angle:
                    angle=np.deg2rad(oblique_angle)
                    sideways=np.cos(angle)*radial+np.sin(angle)*perpendicular
                else:
                    sideways=lateral_nudge*perpendicular
                    if reverse_last_release:
                        sideways[-1]*=-1
                if release_bend is not None and phase>.5:
                    # Integrate two equal increments in the assembly frame, each
                    # following the current common rotation in world coordinates.
                    right_angle=sideways[:,[1,0]]*[-1,1]
                    if release_bend=='opposed':
                        right_angle[-1]*=-1
                    sideways=(.5*sideways+(phase-.5)*right_angle)/phase
                offset=np.zeros_like(points)
                for j,parent in enumerate(parents):
                    offset[j+1]=offset[parent]+sideways[j]-radial[j]
                points+=offset-offset.mean(0)
                relative=points[1:]-points[parents]-(2*radius+gaps)[:,None]*axes
                np.testing.assert_allclose(relative,sideways,atol=1e-12)
                expected_length=np.linalg.norm(radial,axis=1)
                if release_bend is not None and phase>.5:
                    expected_length*=np.hypot(.5,phase-.5)/phase
                np.testing.assert_allclose(np.linalg.norm(relative,axis=1),expected_length,atol=1e-12)
            if contact is not None:
                points=points-time/4*movement
                if target>=0:
                    excursion=.5*min(time,4-time)*side*.010*scale
                    points=points+(np.asarray(owner)==owner[target])[:,None]*excursion*rotation(theta)[:,1]
            if record_positions:
                recorded_positions.append(points.copy())
            shapes=[(pos,np.array([radius,thick]),tuple(coat),ang) for pos,coat in zip(points,coats,strict=True)];keys=list(owner)
            for j,is_open in enumerate(bits):
                parent=parents[j];axis=axes[j];link_angle=angles[j]
                if touching or is_open:
                    half=gaps[j]*(.25 if touching else .10)
                    width=thick*(.28 if touching else .70)
                    for idx,sign in ((parent,1),(j+1,-1)):
                        shapes.append((points[idx]+sign*(radius+half)*axis,np.array([half,width]),connector,link_angle));keys.append(owner[idx])
                else:
                    shapes.append(((points[parent]+points[j+1])/2,np.array([gaps[j]/2,.28*thick]),connector,link_angle));keys.append(owner[parent])
            if individual_link_evidence and time in (0,4):
                assert len(shapes)==n+2*(n-1)
                alternatives=[shapes[:n+2*j]+shapes[n+2*j+2:] for j in range(n-1)]
                individual_views.append(render_rows(b,alternatives,height))
            if any(np.any(abs(p)+abs(rotation(a))@e>limits) for p,e,_,a in shapes):raise Reject('wall')
            material.append(sum(4*np.prod(v[1]) for v in shapes))
            stages.append(shapes);without.extend([shapes[:i]+shapes[i+1:] for i in range(n)])
            if time==0:after=[[v for k,v in zip(keys,shapes,strict=True) if k!=removed] for removed in range(groups)]
            if all_departures and 0<time<4:
                middle_lifts.append(render_rows(b,[[v for k,v in zip(keys,shapes,strict=True) if k!=removed] for removed in range(groups)],height))
            if (end_departures or all_departures) and time==4:
                lifted=[[v for k,v in zip(keys,shapes,strict=True) if k!=removed] for removed in range(groups)]
                final_removals.append(render_rows(b,lifted,height))
        raw=render_rows(b,stages+without+after,height);frames=raw[:num_frames]
        if isolated_cap_masks:
            single=render_rows(b,[[cap] for stage in stages for cap in stage[:n]],height)
            isolated_masks.append((np.abs(single.astype(np.int16)-empty).max(-1)>10).reshape(num_frames,n,128,128))
        if capture_high:
            high_movies.append(render_rows(b,stages,height,output_size=256))
        visible=abs(frames[:,None].astype(np.int16)-raw[num_frames:num_frames*(n+1)].reshape(num_frames,n,128,128,3)).max(-1)>10
        if expansion is not None:
            edge_paths.append(endpoints);edge_masks.append(visible[:,[0,-1]])
        if require_cap_visibility and ((visible.sum((-1,-2))<12).any() or (visible.sum(1)>1).any()):raise Reject('cap visibility')
        if ((abs(frames.astype(np.int16)-empty).max(-1)>10)&~keep).any():raise Reject('outside observed tray')
        if cap_evidence:cap_masks.append(visible[0])
        if track_evidence:track_masks.append(visible)
        if link_evidence:without_links.append(render_rows(b,[stages[0][:n]],height)[0])
        removed=raw[num_frames*(n+1):]
        if len(removed)==1:np.testing.assert_array_equal(removed[0],empty)
        if all_departures:pose_lifts.append([removed,*middle_lifts,final_removals[-1]])
        departures.append(removed);movies.append(frames)
    np.testing.assert_allclose(material,material[0],rtol=1e-12,atol=0)
    if touching:np.testing.assert_array_equal(np.stack(movies)[:,0],np.repeat(movies[0][None,0],len(movies),axis=0))
    if expansion=='matched':
        if np.max(abs(np.asarray(edge_paths)[1:]-edge_paths[1]))>1e-12:raise AssertionError('physical endpoints differ')
        if np.any(np.asarray(edge_masks)[1:]!=edge_masks[1]):raise Reject('endpoint masks differ')
    if isolated_cap_masks:meta['isolated_cap_masks']=np.stack(isolated_masks)
    if capture_high:meta['movies_high']=np.stack(high_movies)
    if all_departures:meta['pose_lifts']=pose_lifts
    if cap_evidence:meta['cap_masks']=np.stack(cap_masks)
    if end_departures:meta['end_departures']=final_removals
    if track_evidence:meta['track_masks']=np.stack(track_masks)
    if record_positions:
        meta['world_positions']=np.asarray(recorded_positions).reshape(len(movies),num_frames,n,2)
    if individual_link_evidence:
        meta['individual_link_removals']=np.asarray(individual_views).reshape(len(movies),2,n-1,128,128,3)
    if link_evidence:meta['without_links']=np.stack(without_links)
    return dict(**meta,empty=empty,movies=np.stack(movies),departures=departures,area=material[0])


@torch.inference_mode()
def observed_pairs(z,det,*,return_masks=False):
    frames=z['movies'].reshape(-1,128,128,3);ch=abs(frames.astype(np.int16)-z['empty']).max(-1)>10
    masks=[]
    for logits,delta in zip(det(torch.from_numpy(frames)).numpy(),ch,strict=True):
        m=partition(logits,window(z))[0];masks.append(m[(m&delta).sum((1,2))>=.5*m.sum((1,2))])
    yield from pairs_from_masks(z,masks,return_masks=return_masks)


def pairs_from_masks(z,masks,*,return_masks=False):
    for w in range(len(z['movies'])):
        ms=masks[w*5:w*5+5];loc=np.full((5,max(map(len,ms)),2),np.nan)
        for t,m in enumerate(ms):
            loc[t,:len(m)]=np.array([np.argwhere(v).mean(0) for v in m]).reshape(-1,2)
        n,pairs,x=candidates(loc,16);m=ms[0]
        gone=abs(z['movies'][w,0].astype(np.int16)-z['departures'][w]).max(-1)>10
        flags=(m[:,None]&gone).sum((-1,-2))>=.5*m.sum((-1,-2))[:,None]
        ok=flags.sum(1)==1
        labels=np.array([float(flags[a].argmax()!=flags[b].argmax()) if ok[a] and ok[b] else np.nan for a,b in pairs])
        rgb=np.array(patches(loc[0],pairs,z['movies'][w,0],z['empty']))
        row=(n,pairs,x,rgb,labels,int(ok.sum()))
        yield (*row,m) if return_masks else row


@torch.inference_mode()
def read_scene(z,det,nets):
    out={a:[] for a in (*nets,'departure')};known=total=0
    for n,pairs,x,rgb,labels,mapped in observed_pairs(z,det):
        known+=mapped;total+=n
        links=[e for e,y in zip(pairs,labels,strict=True) if y==0]
        out['departure'].append(components(n,links)[0])
        for arm,(mot,app) in nets.items():
            if pairs:
                yes=(batch_scores(mot,np.array(x))<.5)&(patch_scores(app,rgb,'full')<.5)
                links=[e for e,selected in zip(pairs,yes,strict=True) if selected]
            else:links=[]
            out[arm].append(components(n,links)[0])
    return out,[int(known),total]


def run(root,c):
    home=root.parent;cam=home/'camera-exposure';nets=[];det=[]
    for s in (0,1):
        det.append(load(home/'near-pair-fit',s,'near'));d={}
        for arm in ARMS:
            args=dict(map_location='cpu',weights_only=True)
            w=({k:torch.load(cam/'start'/f'{s}-{k}.pt',**args) for k in ('motion','appearance')} if arm=='start'
               else torch.load(cam/'results'/f'{s}-{arm}.pt',**args))
            mot=BindingModel('raw').eval();app=model().eval();mot.load_state_dict(w['motion']);app.load_state_dict(w['appearance']);d[arm]=(mot,app)
        nets.append(d)
    ids=[];bad=Counter();stats={};audit=np.zeros((2,2),int)
    for rank in range(16):
        for at in range(1000):
            ident=434000000+c*200000+rank*1000+at
            try:allz={(q,t,n):build_chain(ident,c,rank,(.85,1.15)[q],t,n) for q,t,n in product((0,1),(0,1),(3,4))};break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((c,rank,bad))
        ids.append(ident)
        for (q,t,n),z in allz.items():
            if rank==0 and q==0 and c==0:np.savez_compressed(root/f'example-{t}-{n}.npz',movies=z['movies'],empty=z['empty'])
            for s in (0,1):
                out,counts=read_scene(z,det[s],nets[s]);audit[s]+=counts
                for a,y in out.items():stats.setdefault(f'{s}_{q}_{t}_{n}_{a}',[]).append(y)
    np.savez_compressed(root/f'cell-{c}.npz',ids=ids,**stats)
    (root/f'cell-{c}.json').write_text(json.dumps(dict(ids=ids,rejected=bad,readable_total=audit.tolist()))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('c',type=int);a=p.parse_args();run(a.root,a.c)
