"""Held mixed assemblies with blue/purple paint and either one or two releasable links."""
from itertools import product
import numpy as np
from dense_motion.three_cap_assembly import scene,box_tokens,hopper_px,window,rotation,render_rows,Reject
from dense_motion.two_groups import overlap


def film(ident,cell,rank):
    rng=np.random.default_rng(ident);base=scene(ident,cell);tray=base.scene.box
    empty=render_rows(base,[[]])[0];keep=window(dict(box=box_tokens(base),hopper=hopper_px(base,128,8)[0]))
    n=2+(cell+rank)%2;extent=rng.uniform(.010,.012);half=rng.uniform(.0055,.007)
    gap=2*extent+4*half
    dims=np.array([extent,extent]);width=.28*extent
    solid_size=rng.uniform(.015,.019)*np.array([1.,.77])
    theta=rng.uniform(0,2*np.pi);spin=rng.choice([-1,1])*rng.uniform(.23,.48)
    dirs=np.array([[1.,0.],[0.,(-1.)**(rank//2+cell)]])[:n-1]
    offset=rng.uniform(-.007,.007,2);side=(-1.)**(rank//2+cell)
    normal=rotation(theta)[:,1]
    shifts=rng.uniform(-.009,.009,(2,2))
    paint=((.25,.47,.93,1.),(.74,.37,.82,1.))[(rank//2+cell)%2]
    rod=(tuple(tray.color),paint)[(rank//4+cell)%2]
    limits=np.asarray(tray.inner_size)/2-.004
    movies=[];witnesses=[];amounts=[]
    for grow in (0,1):
        row=[];owner_row=[];area_row=[]
        for bits in product((0,1),repeat=n-1):
            stages=[];removals=[];area=[]
            part_owner=1+np.r_[0,np.cumsum(bits)].astype(int)
            total=2+sum(bits)
            for f in range(5):
                t=f/4;angle=theta+t*spin;axes=dirs@rotation(angle).T
                # Release along a fixed direction with both sideways and outward components.
                perp=axes[:,::-1]*[-1,1]
                travel=np.deg2rad(35)
                release=(np.cos(travel)*perp+np.sin(travel)*axes)*.018*max(2*t-1,0)*np.asarray(bits)[:,None]
                diff=gap*axes+release
                positions=np.vstack((np.zeros(2),np.cumsum(diff,axis=0)))
                positions=positions-positions.mean(0)+offset-side*normal*.038+shifts[1]*t
                solid=(offset+side*normal*.045+shifts[0]*t,solid_size*(1+.35*grow*t),paint,angle)
                shapes=[solid];labels=[0]
                for j,point in enumerate(positions):
                    shapes.append((point,dims,paint,angle));labels.append(part_owner[j])
                for j,axis in enumerate(axes):
                    for node,sign in ((j,1),(j+1,-1)):
                        shapes.append((positions[node]+sign*(extent+half)*axis,np.array([half,width]),rod,np.arctan2(axis[1],axis[0])))
                        labels.append(part_owner[node])
                if any(overlap(solid,v) for v in shapes[1:]):raise Reject('overlap with intact solid')
                if any((np.abs(p)+np.abs(rotation(a))@e>limits).any() for p,e,_,a in shapes):raise Reject('wall')
                stages.append(shapes);area.append(sum(4*np.prod(v[1]) for v in shapes))
                if f in (0,4):removals.extend([[v for group,v in zip(labels,shapes,strict=True) if group!=i] for i in range(total)])
            raw=render_rows(base,stages+removals);clip=raw[:5]
            if ((np.abs(clip.astype(np.int16)-empty).max(-1)>10)&~keep).any():raise Reject('outside observed tray')
            erased=raw[5:].reshape(2,total,128,128,3)
            hit=np.abs(clip[[0,4],None].astype(np.int16)-erased).max(-1)>10
            unique=hit & (hit.sum(1,keepdims=True)==1)
            if (unique.sum((-1,-2))<12).any():raise Reject('insufficient filmed removal evidence')
            owner_row.append(np.where(unique.any(1),1+unique.argmax(1),0).astype(np.uint8))
            row.append(clip);area_row.append(area)
        movies.append(row);witnesses.append(owner_row);amounts.append(area_row)
    clips=np.array(movies);amount=np.array(amounts)
    np.testing.assert_array_equal(clips[:,:,0],np.broadcast_to(clips[0,0,0],clips[:,:,0].shape))
    np.testing.assert_allclose(amount,np.broadcast_to(amount[:,:1],amount.shape))
    np.testing.assert_allclose(amount[0],amount[0,0,0]);assert (amount[1,:,-1]>amount[0,:,-1]).all()
    return dict(clips=clips,owners=np.array(witnesses),empty=empty,keep=keep,parts=n)
