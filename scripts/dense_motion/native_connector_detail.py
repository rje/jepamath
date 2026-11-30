"""Compare observed RGB detail at fixed native tracks, with interpolation and identity controls."""
from pathlib import Path
from itertools import product
import json
import argparse
import numpy as np
import torch
from dense_motion.mixed_paint_lesson_score import networks,PAINTS
from dense_motion.close_pair_paint_data import HELD
from dense_motion.conditional_image_data import BLUE
from dense_motion.three_cap_assembly import build
from dense_motion.two_groups import scene,render_rows,downsample
from dense_motion.covered_assemblies import visible_tracks,candidates,patches,patch_scores,batch_scores,components
from dense_motion.covered_memory_score import score

SOURCES=('native128','enlarged','camera256')


def sources(root,c):
    study=root.parent/'mixed-paint-lesson';folder=study/'memory'/f'cell-{c}'
    dest=root/f'cell-{c}';dest.mkdir(exist_ok=True,parents=True);ids=json.loads((folder/'manifest.json').read_text())['ids']
    palette=np.c_[HELD[[0,2]],np.ones(2)]
    for rank,ident in enumerate(ids):
        scale=(.85,1.15)[rank%2];height=.009*scale;layout=scene(ident,c);mask=np.zeros(3,int);mask[(rank+c)%3]=1
        result={'empty':render_rows(layout,[[]],height,output_size=256)[0]}
        with np.load(folder/f'{ident}.npz') as low:
            np.testing.assert_array_equal(downsample(result['empty'][None],128)[0],low['empty'])
            for name,p in zip(PAINTS,(None,BLUE,palette[mask],palette[1-mask]),strict=True):
                images=[]
                for site in (0,1):
                    touch=site==(rank//2)%2
                    z=build(ident,c,rank,scale=scale,matched=True,touching=touch,common_motion=not touch,
                            outward=True,site=site,paint_override=p)
                    lid=(np.array([(.073,-.073)[site],0]),np.array([.067,.108]))
                    ims=render_rows(layout,[g[0] for g in z['geometry']],height,[lid],output_size=256)
                    np.testing.assert_array_equal(downsample(ims,128),low[name][site,:,0])
                    images.extend(ims)
                result[name]=np.stack(images)
        np.savez_compressed(dest/f'{ident}.npz',**result)
    (dest/'manifest.json').write_text(json.dumps(dict(ids=ids))+'\n')


def enlarge(x):
    im=torch.from_numpy(x).permute(0,3,1,2).float()
    return torch.nn.functional.interpolate(im,scale_factor=2.,mode='bilinear',align_corners=False).round().byte().permute(0,2,3,1).numpy()


@torch.inference_mode()
def evaluate(root,c,finished):
    study=root.parent/'mixed-paint-lesson';data=study/'memory'/f'cell-{c}';hi=root/f'cell-{c}'
    ids=json.loads((hi/'manifest.json').read_text())['ids']
    nets=[networks(study,s,finished) for s in (0,1)];arm='mixed-8000' if finished else 'start'
    results={}
    for ident in ids:
        with np.load(data/f'{ident}.npz') as raw,np.load(hi/f'{ident}.npz') as fine:
            z={k:raw[k] for k in ('closed','empty','box','hopper')}
            for p in PAINTS:
                z['movies']=raw[p];native=z['movies'][:,:,0].reshape(8,128,128,3)
                refs=[z['empty'],enlarge(z['empty'][None])[0],fine['empty']];images=[native,enlarge(native),fine[p]]
                case={k:[] for k in SOURCES}
                for det,mot,apps in nets:
                    tracks,starts,xy=visible_tracks(z,det);np.testing.assert_array_equal(native,starts)
                    pred={k:[] for k in SOURCES};sizes=[]
                    for o,loc in enumerate(tracks):
                        n,pairs,x=candidates(loc,16);sizes.append(n)
                        if pairs:
                            motion=batch_scores(mot,np.array(x))<.5
                            rgb=[patches(loc[0],pairs,im[o],ref,backmap=None if j==0 else lambda pts:2*pts+.5)
                                 for j,(im,ref) in enumerate(zip(images,refs,strict=True))]
                            app=patch_scores(apps[arm],np.concatenate(rgb),'full').reshape(3,-1)
                            votes=(app<.5)&motion
                        else:votes=[[] for _ in SOURCES]
                        for src,choice in zip(SOURCES,votes,strict=True):
                            pred[src].append(components(n,[pair for pair,v in zip(pairs,choice,strict=True) if v])[0])
                    for src in SOURCES:case[src].append((pred[src],xy,sizes))
                for src in SOURCES:results.setdefault((p,src),[]).append(case[src])
    for (p,src),rows in results.items():
        dest=root/'scores'/f'{p}-{arm}-{src}';dest.mkdir(exist_ok=True,parents=True)
        packet=dict(ids=ids,counts=[[v[0] for v in case] for case in rows],locations=[[v[1] for v in case] for case in rows],native=[[v[2] for v in case] for case in rows])
        if src=='native128':
            old=np.load(study/'scores/memory'/f'{p}-{arm}'/f'cell-{c}.npz')
            for k,val in packet.items():np.testing.assert_array_equal(val,old[k])
        np.savez_compressed(dest/f'cell-{c}.npz',**packet)


def summary(root,finished):
    stats={}
    for p,a,src in product(PAINTS,(('start','mixed-8000') if finished else ('start',)),SOURCES):
        key=f'{p}-{a}-{src}';folder=root/'scores'/key;score(folder,462,root.parent)
        stats[key]=json.loads((folder/'summary.json').read_text())
    (root/('final.json' if finished else 'baseline.json')).write_text(json.dumps(stats,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--render',action='store_true');p.add_argument('--finished',action='store_true')
    a=p.parse_args()
    if a.render:sources(a.root,a.cell)
    elif a.cell is None:summary(a.root,a.finished)
    else:evaluate(a.root,a.cell,a.finished)
