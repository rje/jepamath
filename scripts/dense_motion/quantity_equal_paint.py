"""Count separately moving complete appearances with an exactly matched foreground histogram."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from dense_motion.quantity_density_exam import load_model
from dense_motion.quantity_product_source import peaks


def sprite(high,mask,width):
    y,x=np.where(mask)
    box=(slice(y.min(),y.max()+1),slice(x.min(),x.max()+1))
    height,length=mask[box].shape
    size=tuple(max(1,round(width*k/max(height,length))) for k in (length,height))
    use=np.array(Image.fromarray(mask[box]).resize(size,Image.Resampling.NEAREST),bool)
    color=np.array(Image.fromarray(high[box]).resize(size,Image.Resampling.NEAREST))
    if not use.any():raise ValueError('Donor disappears after rasterization')
    return color,use


def paste(image,used,center,color,mask):
    height,width=mask.shape;y,x=center-np.array([height//2,width//2])
    target=np.s_[y:y+height,x:x+width]
    if (used[target]&mask).any():raise ValueError('Overlapping inventory')
    image[target][mask]=color[mask];used[target]|=mask


@torch.inference_mode()
def layout(args, models=None):
    home,bank,p,k=args;index=int(p.stem.split('-')[-1]);rng=np.random.default_rng([bank,index,k])
    torch.set_num_threads(1)
    with np.load(p) as f:
        bg=np.asarray(Image.fromarray(f['low']).resize((128,128),Image.Resampling.BILINEAR))
        small,mask=sprite(f['high'],f['mask'],int(rng.integers(8,12)))
    large=small.repeat(2,0).repeat(2,1);big=mask.repeat(2,0).repeat(2,1)
    base=np.array([(y,x) for y in (20,62,104) for x in (17,48,79,110)])
    sites=base+rng.integers(-2,3,base.shape)
    speed=rng.integers(-1,2,base.shape);speed[(speed==0).all(1),0]=1
    if models is None:
        models=[load_model(home/'quantity-high-stock','context',s) for s in (0,1)]
    outcomes=[];area_rows=[]
    for shared in range(7):
        pos=rng.permutation(len(sites));clips=[];areas=[]
        for t in range(5):
            at=sites+(t-2)*speed;pair=[];masks=[]
            for rich in (False,True):
                im=bg.copy();included=np.zeros(bg.shape[:2],bool)
                for j in pos[:shared]:paste(im,included,at[j],small,mask)
                if rich:
                    for j in pos[shared:shared+4]:paste(im,included,at[j],small,mask)
                else:paste(im,included,at[pos[shared]],large,big)
                pair.append(im);masks.append(included)
            # Equality is exact in each channel and for each RGB triplet by pixel replication.
            if masks[0].sum()!=masks[1].sum():raise ValueError('Paint area differs')
            if t==0:
                cols=[np.unique(img[use],axis=0,return_counts=True) for img,use in zip(pair,masks)]
                if any(not np.array_equal(a,b) for a,b in zip(*cols)):raise ValueError('RGB histograms differ')
            clips.append(pair);areas.append(masks[0].sum())
        clips=np.stack(clips);area_rows.append(int(areas[0]))
        if k==0 and shared in (0,4):np.savez_compressed(home/f'quantity-sign-{bank}'/f'paint-{index}-{shared}.npz',clips=clips)
        raw=abs(clips.astype('i2')-bg).max(-1).clip(0,48).astype('f').reshape(-1,128,128)/48
        reads=[]
        for model in models:
            heat=model(torch.tensor(raw[:,None])).square()[:,0].numpy()
            counts=np.array([peaks(view) for view in heat]).reshape(5,2)
            reads.append(np.median(counts,axis=0))
        outcomes.append(reads)
    return index,outcomes,area_rows


def study(home,bank):
    if bank==992 and not json.loads((home/'quantity-sign-990/paint.json').read_text())['qualified']:return
    folder=home/f'quantity-sign-{bank}';folder.mkdir(exist_ok=True)
    sources=sorted((home/'quantity-independent-reader').glob('family-*.npz'));assert len(sources)==17
    with ProcessPoolExecutor(8) as pool:rows=list(pool.map(layout,[(home,bank,p,k) for p in sources for k in range(6)]))
    ids,reads,area=map(np.array,zip(*rows));low,high=reads[...,0],reads[...,1];seq=np.arange(7)[None,:,None]
    exact=(low==seq+1)&(high==seq+4);delta=(high-low==3)
    split=[exact[ids%2==odd].mean((0,1)).tolist() for odd in (1,0)]
    stock=exact.mean(0);passed=min(np.ravel(split))>=.90 and stock.min()>=.85
    d=dict(qualified=bool(passed),families=17,layouts=len(rows),area_exact=True,split=split,
           joint_by_stock=stock.tolist(),delta_by_stock=delta.mean(0).tolist(),
           mean_low=low.mean(0).tolist(),mean_high=high.mean(0).tolist(),
           by_family={str(i):exact[ids==i].mean((0,1)).tolist() for i in np.unique(ids)})
    (folder/'paint.json').write_text(json.dumps(d,indent=2))
    np.savez_compressed(folder/'paint.npz',reads=reads,ids=ids,area=area)
    print(bank,passed,split,stock.tolist(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);a=p.parse_args()
    for bank in (990,992):study(a.home.resolve(),bank)
