"""Trainable footage in which independent movements disambiguate nearby visible pieces."""
import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np
import torch
from scipy.ndimage import label,distance_transform_edt
from inventory_material.exact import render_stocks
from inventory_static.render import scene, Reject, box_tokens, hopper_px
from motion_grouping.footprints import difference,motion_target
from dense_motion.data import window
from dense_motion.evaluate import load,partition
from dense_motion.profile_transfer import matched
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe

NAMES=('wide','near','rigid')


def film(sid,c,rank,paint_override=None):
    rng=np.random.default_rng(sid)
    b=scene(sid,c)
    col=paint_override if paint_override is not None else ((.95,.54,.12,1.),(.26,.90,.55,1.))[rank%2]
    b=b.model_copy(update={'objects':[o.model_copy(update={'color':col}) for o in b.objects]})
    tr=b.scene.box
    info=dict(box=box_tokens(b))
    info['hopper'],info['ring']=hopper_px(b,128,8)
    keep=window(info)
    rr=rng.uniform(.0105,.0145)
    shape=('box','cylinder')[(rank//2+c)%2]
    axis=np.eye(2)[(rank//4+c)%2]
    perp=axis[::-1]
    pos=rng.uniform(-.042,.042,2)
    size=np.full(2,rr)
    near=rng.uniform(.004,.012);wide=rng.uniform(.022,.030)
    step=rng.uniform(.055,.063)
    sideways=rng.uniform(.026,.035)
    data=info.copy()
    audit={}
    for arm,gap in [('wide',wide),('near',near),('rigid',0.)]:
        style='box' if arm=='rigid' else shape
        if arm=='rigid':
            # Preserve the two original footprints' combined physical area.
            dim=(2*rr*axis+rr*perp)*(np.sqrt(np.pi/4) if shape=='cylinder' else 1.)
            parts=[(pos,dim)]
        else:parts=[(pos+sg*(rr+gap/2)*axis,size) for sg in (-1,1)]
        rows=[parts,[]]+[parts[:j]+parts[j+1:] for j in range(len(parts))]
        for j,(xy,dim) in enumerate(parts):
            sg=(-1,1)[j]
            mid=xy+sg*axis*step+perp*sideways
            last=xy+sg*axis*step-perp*sideways
            for moved in np.concatenate((np.linspace(xy,mid,5)[1:],np.linspace(mid,last,5)[1:])):
                if np.any(abs(moved)+dim+.002>=np.asarray(tr.inner_size)/2):
                    raise Reject('trajectory near wall')
                rows.append(parts[:j]+[(moved,dim)]+parts[j+1:])
        im=render_stocks(b,.018,rows,style,posed=True)[0]
        effective=[np.concatenate((im[:1],im[2+len(parts)+8*j:2+len(parts)+8*(j+1)])) for j in range(len(parts))]
        support=np.stack([motion_target(v) for v in effective])
        truth=difference(im[0],im[2:2+len(parts)])
        iou=(truth&support).sum((1,2))/(truth|support).sum((1,2)).clip(min=1)
        if np.any(iou<.98) or np.any(truth.sum((1,2))<12) or (support.sum(0)>1).any() or (support&~keep).any():
            raise Reject('independent movement does not resolve each piece')
        union=difference(im[0],im[1])&keep
        if (union&support.any(0)).sum()/(union|support.any(0)).sum()<.98:
            raise Reject('unexplained visible pixels')
        data[arm]=np.stack(effective)
        data[arm+'_masks']=support
        audit[arm]=dict(connected=bool(label(union,np.ones((3,3)))[1]==1),gap=float(distance_transform_edt(~truth[0])[truth[1]].min()) if len(parts)==2 else None,min_iou=float(iou.min()))
    return data,audit


@torch.inference_mode()
def cache(root,c,stream,ranks):
    dest=root/f'cell-{c}'; dest.mkdir(parents=True,exist_ok=True)
    nets=[load(root.parent/'thin-motion',s,'thin') for s in range(2)] if stream==392 else []
    reserve=[];rejections=Counter(); rows=[]
    for rank in range(ranks):
        for at in range(750):
            sid=stream*1000000+c*200000+rank*1000+at
            try:z,stats=film(sid,c,rank); break
            except Reject as e:rejections[str(e)]+=1
        else:raise RuntimeError((rank,rejections))
        rows.append(dict(seed=sid,stats=stats))
        np.savez_compressed(dest/f'{sid}.npz',**z)
        ims=np.stack([z[k][0,0] for k in NAMES])
        reserve.append([[len(a)==len(t) and matched(a,t).all() for a,t in zip([partition(p,window(z))[0] for p in net(torch.from_numpy(ims)).numpy()],[z[k+'_masks'] for k in NAMES],strict=True)] for net in nets])
    (dest/'manifest.json').write_text(json.dumps(dict(rows=rows,rejected=dict(rejections)))+'\n')
    if nets:np.save(root/f'out-{c}.npy',reserve)


def summary(root):
    a=np.concatenate([np.load(root/f'out-{c}.npy') for c in range(4)]).astype(float)
    rd=draws(4,16,392115)
    q={}
    for s in (0,1):
        q[s]={n:describe(a[:,s,j],rd) for j,n in enumerate(NAMES)}
        q[s]['gap']=describe(a[:,s,0]-a[:,s,1],rd)
    rows=[v for c in range(4) for v in json.loads((root/f'cell-{c}/manifest.json').read_text())['rows']]
    evidence={k:dict(connected=sum(v['stats'][k]['connected'] for v in rows),minimum_iou=min(v['stats'][k]['min_iou'] for v in rows)) for k in NAMES}
    qualify=q[1]['gap'][0]>=.1 and q[1]['gap'][1]>0 and all(q[s][k][0]>=.9 for s in (0,1) for k in ('wide','rigid'))
    (root/'summary.json').write_text(json.dumps(dict(systems=q,evidence=evidence,qualify=qualify),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--stream',type=int,default=392);p.add_argument('--ranks',type=int,default=16)
    a=p.parse_args()
    if a.cell is None:summary(a.root)
    else:cache(a.root,a.cell,a.stream,a.ranks)
