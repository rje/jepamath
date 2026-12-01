"""Use changed RGB in a physical group removal to label pairs of visible trajectories."""
import argparse,hashlib,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.ndimage import label,center_of_mass,maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch
from dense_motion.quantity_density_exam import load_model
from dense_motion.quantity_equal_groups import materials


def tracks_from_maps(maps,refine=False):
    points=[]
    for heat in maps:
        peak=(heat>=.4)&(maximum_filter(heat,5)==heat);cc,n=label(peak,np.ones((3,3)))
        positions=np.array(center_of_mass(peak,cc,range(1,n+1))).reshape(-1,2)
        if refine:
            for j,(cy,cx) in enumerate(positions):
                y,x=int(round(cy)),int(round(cx))
                y0,x0=max(0,y-3),max(0,x-3)
                patch=heat[y0:y+4,x0:x+4]
                positions[j]=np.array(center_of_mass(patch))+[y0,x0]
        if not len(positions) or len(points) and len(positions)!=len(points[0]):return None
        if points:
            _,order=linear_sum_assignment(cdist(points[-1],positions));positions=positions[order]
        points.append(positions)
    return np.array(points).transpose(1,0,2)


def changed_tracks(paths,frames,after,empty):
    flags=[]
    for t,(im,rm) in enumerate(zip(frames,after)):
        fg=abs(im.astype('i2')-empty).max(-1)>10;cc,n=label(fg,np.ones((3,3)))
        delta=abs(im.astype('i2')-rm).max(-1)>10
        observed=np.array(center_of_mass(fg,cc,range(1,n+1)))
        if n!=len(paths):return None
        dist=cdist(paths[:,t],observed);a,b=linear_sum_assignment(dist)
        if dist[a,b].max()>3:return None
        changed=np.unique(cc[delta])
        flags.append(np.isin(b+1,changed))
    return flags[0] if np.all(np.array(flags)==flags[0]) else None


@torch.inference_mode()
def one(args):
    home,root,cell,k=args;torch.set_num_threads(1)
    ident=802000000+cell*10000+k;rng=np.random.default_rng([802,cell,k])
    result=materials(rng,6,cell,np.random.default_rng([ident,83]))
    if result is None:return dict(ident=ident,physical=False),[[],[]]
    full,reduced,empty=result
    np.savez_compressed(root/f'{ident}.npz',full=full,reduced=reduced,empty=empty)
    signal=abs(full.astype('i2')-empty).max(-1).clip(0,48).astype('f')/48
    inputs=[[],[]];counts=[]
    for seed in range(2):
        maps=load_model(home/'quantity-context-density','context',seed)(torch.tensor(signal.reshape(-1,1,128,128))).square()[:,0].numpy().reshape(2,5,128,128)
        accepted=0
        for arm,(heat,frames,after) in enumerate(zip(maps,full,reduced)):
            paths=tracks_from_maps(heat)
            if paths is None:continue
            removed=changed_tracks(paths,frames,after,empty)
            if removed is None:continue
            accepted+=1
            rel=paths-paths[:,:1]
            for i,j in zip(*np.triu_indices(len(paths),1)):
                if removed[i] or removed[j]:
                    inputs[seed].append((rel[[i,j]].astype('f'),int(removed[i] and removed[j]),ident,arm))
        counts.append(accepted)
    return dict(ident=ident,physical=True,accepted_per_seed=counts),inputs


def stage(home):
    q=json.loads((home/'quantity-equal-groups/pilot.json').read_text())
    if not q['qualified']:return
    root=home/'quantity-group-lessons';dest=root/'upload';dest.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(4) as pool:records=list(pool.map(one,[(home,root,c,k) for c in (0,2) for k in range(32)]))
    rows=[r for r,_ in records];arrays={};classes=[]
    for seed in range(2):
        examples=[p for _,arms in records for p in arms[seed]]
        x,y,ids,arm=map(np.array,zip(*examples))
        arrays[f'x{seed}']=x;arrays[f'y{seed}']=y
        # Source grouping for a matched control; no count, partition ID, or simulator trajectory.
        arrays[f'episode{seed}']=2*ids+arm
        classes.append(np.bincount(y,minlength=2).tolist())
    f=dest/'pairs.npz';np.savez_compressed(f,**arrays)
    kept=np.sum([r['accepted_per_seed'] for r in rows if r['physical']],axis=0)
    d=dict(qualified=bool(min(kept)>=.8*128 and np.min(classes)>=100),physical_layouts=sum(r['physical'] for r in rows),
        attempted_movies=128,complete_movies=kept.tolist(),class_counts=classes,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),rows=rows)
    (root/'preflight.json').write_text(json.dumps(d,indent=2)+'\n')
    print(d['qualified'],d['physical_layouts'],d['complete_movies'],classes,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);stage(p.parse_args().home.resolve())
