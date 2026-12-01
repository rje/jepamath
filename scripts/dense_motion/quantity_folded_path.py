"""Calibrate a visual landmark coordinate from unlabelled equal-step movies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial.distance import cdist
import torch

from dense_motion.quantity_density_exam import load_model
from dense_motion.quantity_flat_tiles import PALETTES
from dense_motion.quantity_path_camera import centers,read
from dense_motion.quantity_path_exam import ARMS,LEGAL,PAIRED,MASKS,SLICES,models,run_arm
from dense_motion.quantity_print_exam import net
from dense_motion.quantity_signed_print_exam import addresses,dictionary,printed

METHODS=('filmed steps','shuffled film links','straight projection','transfer world','unpaired world',
         'given positions','given glyphs','unpaired with given positions')


def film(rng,cell,layout):
    vertices=np.array([[-2,1],[-2,0],[-2,-1],[-2,-2],[-1,-2],[0,-2],[1,-2],[2,-2],[2,-1],[2,0],[2,1]])
    angle=rng.uniform(-np.pi,np.pi)
    rot=np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
    vertices=vertices*rng.uniform(18,24,2)*rng.choice([-1,1],2)+rng.uniform(-1,1,(11,2))
    marks=vertices@rot+112+rng.uniform(-9,9,2)
    bg,fg=PALETTES[cell]
    blank=Image.new('RGB',(224,224),bg);board=blank.copy();draw=ImageDraw.Draw(board)
    for x,y in marks:
        r=rng.uniform(2.1,3)
        draw.ellipse((x-r,y-r,x+r,y+r),fill=fg)
    frames=[]
    for x,y in marks+np.array([7,2])@rot:
        image=board.copy();ink=ImageDraw.Draw(image);r=3
        if layout%2:ink.polygon([(x-r,y),(x,y-r),(x+r,y),(x,y+r)],fill=fg)
        else:ink.ellipse((x-r,y-r,x+r,y+r),fill=fg)
        frames.append(np.array(image))
    clips=np.lib.stride_tricks.sliding_window_view(np.arange(11),3).copy()
    reverse=rng.permutation(9)[:4]
    clips[reverse]=clips[reverse,::-1]
    return np.array(blank),np.array(board),np.stack(frames),clips[rng.permutation(9)]


def calibrate(n,triples,anchors,transform):
    result=np.full(n,np.nan)
    if min(anchors)<0 or len(set(anchors))!=2 or (triples<0).any():return result
    # Consecutive inferred displacements must agree. Landmark addresses carry no order.
    we,ws=transform(np.eye(2))
    matrix=np.zeros((len(triples),n))
    for column,coef in enumerate((ws,we-ws,-we)):
        np.add.at(matrix,(np.arange(len(triples)),triples[:,column]),coef)
    free=np.setdiff1d(np.arange(n),anchors);result[anchors]=[0.,1.]
    if len(free):
        result[free]=np.linalg.lstsq(matrix[:,free],-matrix[:,anchors[1]],rcond=None)[0]
    return result


@torch.inference_mode()
def board(args):
    home,bank,i=args;c,k=divmod(i,6);rng=np.random.default_rng([bank,i,970]);torch.set_num_threads(1)
    bg,rail,frames,triples=film(rng,c,k)
    order=rng.permutation(11);invert=np.argsort(order)
    sequence=invert[triples];anchor=invert[[0,1]]
    shuffle=sequence.copy();shuffle[:,2]=rng.permutation(shuffle[:,2])
    image=np.concatenate(([rail],frames[order]));ref=np.concatenate(([bg],np.broadcast_to(rail,frames.shape)))
    signal=abs(image.astype('i2')-ref).max(-1).clip(0,48).astype('f')/48
    result=[];quality=[]
    for seed in (0,1):
        detector=load_model(home/'quantity-high-stock','context',seed)
        maps=torch.cat([detector(v).square() for v in torch.tensor(signal[:,None]).split(4)])[:,0].numpy()
        marks,*objects=map(centers,maps);marks=marks[rng.permutation(len(marks))]
        address=np.full(11,-1,dtype=int)
        for j,token in enumerate(objects):
            if len(token)==1 and len(marks):
                dist=cdist(token,marks)[0]
                if (dist==dist.min()).sum()==1:address[j]=dist.argmin()
        quality.append(len(marks)==11 and np.unique(address[address>=0]).size==11)
        fits=models(home,seed)
        def chart(moves,arm):
            value=calibrate(len(marks),address[moves],address[anchor],fits[arm][0])
            ids=address[invert]
            return np.where(ids>=0,value[np.maximum(0,ids)],np.nan) if len(value) else np.full(11,np.nan)
        proj=read(marks,objects,anchor)[invert]
        result.append([chart(sequence,0),chart(shuffle,0),np.where(proj>=0,proj,np.nan),chart(sequence,1),chart(sequence,2)])
    if k==0:np.savez_compressed(home/f'quantity-sign-{bank}'/f'fold-{c}.npz',frames=frames,triples=triples)
    return result,quality


@torch.inference_mode()
def exam(home,bank):
    if bank==972 and not json.loads((home/'quantity-sign-970/fold.json').read_text())['qualified']:return
    folder=home/f'quantity-sign-{bank}';folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(board,[(home,bank,i) for i in range(24)]))
    camera,quality=map(np.array,zip(*rows))
    np.savez_compressed(folder/'fold-camera.npz',camera=camera,quality=quality)
    dist=abs(camera-np.arange(11));pos=(dist<.5).mean((0,3))
    readers=[net(home/'quantity-print-fit/results',s,'tracked') for s in (0,1)]
    fits=[models(home,s) for s in (0,1)];scores=[]
    rng=np.random.default_rng([bank,201])
    for i in range(24):
        refs=[c*6+rng.integers(6) for c in rng.permutation([j for j in range(4) if j!=i//6])]
        ds=[dictionary(rng) for _ in refs];order=rng.permutation(21);menu=rng.permutation(11)
        board_score=[]
        for face in (0,1):
            scans=[printed(rng,face,d) for d in ds];per_seed=[]
            for s in (0,1):
                obs=[addresses(img,d,readers[s],False) for img,d in zip(scans,ds)]
                given=[addresses(img,d,None,True) for img,d in zip(scans,ds)]
                ms=[]
                for j,m in enumerate(METHODS):
                    channel=j if j<5 else 0
                    arm=1 if j==3 else 2 if j in (4,7) else 0
                    treatment='given positions' if j in (5,7) else m
                    ms.append(run_arm(treatment,camera[i,s,channel],ds,camera[refs,s,channel],
                                      given if j==6 else obs,fits[s][arm],order,menu))
                per_seed.append(ms)
            board_score.append(per_seed)
        scores.append(board_score)
    scores=np.array(scores);v=scores.mean(0);held=scores.reshape(4,6,*v.shape).mean(1)[[1,3]]
    main=held[...,0,:,:2]
    passed=pos[:,0].min()>=.95 and main.min()>=.95 and min((main-held[...,j,:,:2]).min() for j in (1,2,3,4))>=.25
    d=dict(qualified=bool(passed),layouts=24,sites=11,triples_per_layout=9,
           methods=METHODS,position_methods=METHODS[:5],position_accuracy=pos.tolist(),
           position_mae=np.where(np.isfinite(dist),dist,11).mean((0,3)).tolist(),landmark_coverage=quality.mean(0).tolist(),
           axes='font,seed,method,task,slice',tasks=['film to print','fixed print, two teachings'],
           slices=SLICES,mean=v.tolist(),held_by_palette=held.tolist())
    (folder/'fold.json').write_text(json.dumps(d,indent=2))
    np.savez_compressed(folder/'fold-scores.npz',scores=scores)
    print(bank,passed,'position',pos.tolist(),'worst held by method and task',held[...,0].min((0,1,2)).tolist(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('banks',type=int,nargs='+');args=p.parse_args()
    for bank in args.banks:exam(args.home.resolve(),bank)
