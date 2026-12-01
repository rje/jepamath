"""Compare tray detections and visual units with the very same pieces shown alone."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.ndimage import center_of_mass,distance_transform_edt,label
import torch
from dense_motion.quantity_density_exam import load_model,locate,MASS,tray_accuracy


@torch.inference_mode()
def panel(args):
    root,ident=args;torch.set_num_threads(1)
    with np.load(root.parent/'quantity-ending-confirm/films'/f'{ident}.npz') as z:
        keep=z['box'].repeat(8,0).repeat(8,1)&~z['hopper']
        contrast=abs(z['clips'][:,[0,-1]].reshape(-1,128,128,3).astype('i2')-z['empty']).max(-1)*keep
    samples=[];indices=[];npx=[];truth=[]
    for fi,raw in enumerate(contrast):
        cc,n=label(raw>10,np.ones((3,3)));near=distance_transform_edt(cc==0,return_distances=False,return_indices=True)
        owner=cc[tuple(near)]
        for j in range(1,n+1):
            fg=cc==j
            if fg.sum()<3:continue
            cy,cx=center_of_mass(fg);y=int(round(cy));x=int(round(cx))
            samples.append(np.pad(raw.clip(0,48)*(owner==j),32)[y:y+64,x:x+64])
            indices.append(fi);npx.append(fg.sum());truth.append([[32+cy-y,32+cx-x]])
    data=torch.tensor(np.stack(samples)[:,None],dtype=torch.float32)/48
    out=[];peaks=[];piece=[]
    for seed in range(2):
        net=load_model(root,'mixed',seed)
        heat=torch.cat([net(b).square() for b in data.split(16)])[:,0].numpy()
        m=heat.sum((1,2))/MASS
        count=[locate(h,t)[1] for h,t in zip(heat,truth)]
        out.append(np.bincount(indices,weights=m));peaks.append(np.bincount(indices,weights=count));piece.append(m)
    return np.array(out).T,np.array(peaks).T,npx,np.array(piece).T


def run(home):
    root=home/'quantity-mixed-density'
    ids=np.array(json.loads((home/'quantity-ending-confirm/admission.json').read_text())['selected'])
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(panel,[(root,i) for i in ids]))
    val=np.array([r[0] for r in rows]).reshape(24,4,2,2,2)
    count=np.array([r[1] for r in rows]).reshape(val.shape)
    area=np.concatenate([r[2] for r in rows]);mass=np.concatenate([r[3] for r in rows])
    q=np.quantile(area,[.25,.75])
    result=dict(mean_integral_alone=val.mean((0,2,3)).tolist(),mean_peaks_alone=count.mean((0,2,3)).tolist(),
         card_accuracy_integral=tray_accuracy(val,ids).tolist(),card_accuracy_peaks=tray_accuracy(count,ids).tolist(),
         area_quartiles=q.tolist(),small_piece_mass=mass[area<=q[0]].mean(0).tolist(),large_piece_mass=mass[area>=q[1]].mean(0).tolist())
    (root/'development/tray-context.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);run(p.parse_args().home.resolve())
