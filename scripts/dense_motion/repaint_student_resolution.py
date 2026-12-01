"""Can native-resolution inference copy the teacher's scale-selected locations?"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from dense_motion.fractional_marker_effect import assigned
from dense_motion.initial_scale_confirmation import multiscale
from dense_motion.localized_probes import read
from dense_motion.motion_evidence_held import locations,window
from dense_motion.native_motion_forecast import setup
from dense_motion.repaint_student_fit import ARMS,model
from dense_motion.sideways_contact_transfer import render,settings,coatings


def inputs(home):
    metadata=[]
    for pn in (509,511):
        for c in range(4):
            for k in range(24):
                ident=pn*1000000+c*200000+k*1000
                n=3+(k//4+c)%2
                f=home/f'native-strong-rotation-{pn}'/f'{ident}.pkl.gz'
                choices=read(f)['scale_choices']
                film=render(ident,c,k,n,settings(101+c,k,n,False),coatings(ident,c,k,False)[0],sign=0,early_rotation=True)
                scale=np.array([[choices[s,q][0] for q in (0,1)] for s in (0,1)])
                metadata.append((scale,window(film),film['empty']))
    return metadata


@torch.inference_mode()
def qualify(root):
    home=root.parent;student=home/'native-repaint-student'
    with np.load(student/'upload/observations.npz') as d:
        rgb,points=d['rgb'],d['points'][:,:,:,:,0]
        bg=d['empty']
    meta=inputs(home)
    assert len(meta)==len(rgb)==192
    np.testing.assert_array_equal(bg,np.stack([z[2] for z in meta]))
    active=np.stack([v[0] for v in meta])
    # Totals per layout, seed, coating, reader and resolution.
    sums=np.zeros((192,2,2,4,2,4),int)
    base,_=setup(home)
    for s,(original,cut,_) in enumerate(base):
        models=[original]
        for name in ARMS:
            det=model().eval()
            det.load_state_dict(torch.load(student/'results'/f'{s}-{name}.pt',weights_only=True,map_location='cpu'))
            models.append(det)
        for q in (0,1):
            for m,det in enumerate(models):
                for i,(_,keep,_) in enumerate(meta):
                    tensor=torch.from_numpy(rgb[i,q])
                    native=det(tensor)[:,0].sigmoid().numpy()
                    selected=multiscale(det,tensor) if active[i,s,q] else native
                    for k,raw in enumerate(points[s,i,q]):
                        target=raw[raw[:,0]>=0]
                        for method,heat in enumerate((selected[k],native[k])):
                            found=locations(heat,keep,'centroid',cut)
                            hits=int(assigned(target,found).sum())
                            sums[i,s,q,m,method]+=[hits,len(target),len(found),int(hits==len(target)==len(found))]
    exact=sums[...,3]==8
    panels={}
    for i,pn in enumerate((509,511)):
        panels[pn]=exact[i*96:i*96+96].sum(0).tolist()
    net=exact.sum(0)[...,1]-exact.sum(0)[...,0]
    for s,q in np.ndindex(2,2):
        inactive=~active[:,s,q]
        np.testing.assert_array_equal(sums[inactive,s,q,:,0],sums[inactive,s,q,:,1])
    bybank=np.array(list(panels.values()))
    gate=bool((net[:,1,1]>=3).all() and (net[:,0,1]>=-2).all() and
              ((bybank[:,:,1,1,1]-bybank[:,:,1,1,0])>=1).all())
    by_use={}
    for s,q in np.ndindex(2,2):
        for flag in (0,1):
            selected=(active[:,s,q]==flag)
            z=sums[selected,s,q].sum(0)
            by_use[f'{s}_{q}_{flag}']=dict(layouts=int(selected.sum()),perfect=exact[selected,s,q].sum(0).tolist(),
                recall=(z[...,0]/z[...,1].clip(1)).tolist(),precision=(z[...,0]/z[...,2].clip(1)).tolist())
    result=dict(qualifies=gate,systems=['incumbent',*ARMS],resolutions=['original_policy','native_only'],
                bank_exact=panels,gains=net.tolist(),by_policy_trigger=by_use)
    (root/'qualification.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();qualify(a.root)
