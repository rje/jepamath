"""Read physically grounded number and operation card addresses from three printed slots."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch

from dense_motion.quantity_three_signs import SETS,QUERY,one,frozen_operations
from dense_motion.quantity_sign_compare import logits
from dense_motion.quantity_sign_exam import compare_heads,winners

FONTS=['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf']
NUM=[str(i) for i in range(1,11)]
SIGNS=['+','−','×']


def patch(rng,glyph,face):
    font=ImageFont.truetype(FONTS[face],int(rng.integers(25,33)))
    im=Image.new('L',(56,48),255);draw=ImageDraw.Draw(im)
    draw.text((28+int(rng.integers(-2,3)),24+int(rng.integers(-2,3))),glyph,fill=0,anchor='mm',font=font)
    return im.rotate(float(rng.uniform(-5,5)),resample=Image.Resampling.BICUBIC,fillcolor=255)


def encode(im):
    ink=Image.fromarray(255-np.asarray(im))
    box=ink.point(lambda v:255 if v>32 else 0).getbbox()
    if box is None:return np.zeros((28,28),dtype='f')
    area=ink.crop(box);ratio=26/max(area.size)
    size=tuple(max(1,round(v*ratio)) for v in area.size)
    area=area.resize(size,Image.Resampling.LANCZOS);center=Image.new('L',(28,28))
    center.paste(area,((28-size[0])//2,(28-size[1])//2))
    return np.asarray(center,dtype='f')/255


def reference(rng,tokens):
    order=rng.permutation(len(tokens))
    return order,np.stack([encode(patch(rng,tokens[i],0)) for i in order])


def read(im,ref):
    dist=np.mean((encode(im)-ref)**2,(1,2));at=np.flatnonzero(dist==dist.min())
    return int(at[0]) if len(at)==1 else -1


@torch.inference_mode()
def run(home):
    if not json.loads((home/'quantity-sign-868/decision.json').read_text())['qualified']:return
    dest=home/'quantity-sign-874';dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(one,[(home,c,k,874) for c in range(4) for k in range(6)]))
    ids,obs,decks=map(np.array,zip(*rows));cells=ids%1000000//10000;rng=np.random.default_rng(874)
    result=[];token=[];images=[];example=[]
    heads=[compare_heads(home/'quantity-sign-compare',s,'shared-risk')[0] for s in (0,1)]
    experts=[frozen_operations(home,s) for s in (0,1)]
    for i,c in enumerate(cells):
        j,k,l=[rng.choice(np.where(cells==z)[0]) for z in rng.permutation([v for v in range(4) if v!=c])]
        refs=[reference(rng,x) for x in (NUM,SIGNS,NUM,NUM)]
        # Addresses index physical meanings; labels are independently permuted per deck.
        maps=[rng.permutation(n) for n in (10,3,10,10)]
        meanings=[np.argsort(mp)[idx] for mp,(idx,_) in zip(maps,refs)]
        order=rng.permutation(10);per_face=[];token_face=[]
        for face in (0,1):
            option_labels=[patch(rng,NUM[maps[3][n]],face) for n in order]
            ai=np.array([read(im,refs[3][1]) for im in option_labels])
            av=meanings[3][ai];answer_ok=bool((ai>=0).all())
            board=[];tokens=[]
            for ds in SETS:
                qrows=[]
                for a,b in QUERY:
                    ms=[]
                    for m in range(3):
                        truth=[a-1,m,b-1];lex=[NUM,SIGNS,NUM]
                        scan=Image.new('L',(168,48),255)
                        for r,idx in enumerate(truth):scan.paste(patch(rng,lex[r][maps[r][idx]],face),(r*56,0))
                        indices=[read(scan.crop((r*56,0,(r+1)*56,48)),refs[r][1]) for r in range(3)]
                        pred=[meaning[ix] for meaning,ix in zip(meanings,indices)]
                        tokens.append([*(int(ix>=0 and p==v) for ix,p,v in zip(indices,pred,truth)),np.mean((ai>=0)&(av==order))])
                        if i==0 and ds==SETS[0] and (a,b)==QUERY[0]:
                            images.append(np.array(scan));example.append(dict(face=face,operation=m,glyphs=[lex[r][maps[r][n]] for r,n in enumerate(truth)],target=(a+b,a-b,a*b)[m]))
                        seed_rows=[]
                        for s in (0,1):
                            control=[]
                            for method in range(4):
                                addr=truth if method in (1,3) else pred.copy()
                                if method==2:addr[1]=maps[1][pred[1]]
                                e=obs[i,ds[addr[1]],s][None];cal=decks[l:l+1,s];cur=experts[s]
                                cand=cur(cal,e[:,0],e[:,1])
                                route=winners(logits(heads[s],'shared-risk',torch.tensor(e,dtype=torch.float32),torch.tensor(cand,dtype=torch.float32)).numpy())[0]
                                if method==3:route=np.eye(3)[m]
                                x=decks[j,s,addr[0]];y=decks[k,s,addr[2]]
                                output=cur(cal,x,y)[0]
                                values=cal[0,order if method in (1,3) else av]
                                dist=abs(output[:,None]-values[None]);near=(dist==dist.min(1,keepdims=True)).astype(float)
                                near/=np.maximum(1,near.sum(1,keepdims=True))
                                target=(a+b,a-b,a*b)[m];credit=(route[:,None]*near)[:,order==target-1].sum()
                                valid=min(x,y,*values)>0 and (method==3 or e.min()>0)
                                if method in (0,2):valid=valid and min(indices)>=0 and answer_ok
                                control.append(float(credit*valid))
                            seed_rows.append(control)
                        ms.append(seed_rows)
                    qrows.append(np.prod(ms,axis=0))
                board.append(qrows)
            per_face.append(board);token_face.append(np.mean(tokens,axis=0))
        result.append(per_face);token.append(token_face)
    h=np.array(result);v=h.mean(0);p=h.reshape(4,6,*h.shape[1:]).mean(1)
    qualified=(v[...,0].min((1,2,3))>=.75)&(p[[1,3],...,0].min((0,2,3,4))>=.75)&((v[...,0]-v[...,2]).min((1,2,3))>=.25)&(v[...,1].min((1,2,3))>=.75)
    np.savez_compressed(dest/'pilot.npz',ids=ids,hits=h,token=token,images=images)
    d=dict(qualified=bool(qualified.all()),by_font_pass=qualified.tolist(),methods=['pixel address','given address','canonical sign name','given meaning and address'],
        axes='font, worked contrast, query, seed, method',joint=v.tolist(),by_palette=p.tolist(),token_accuracy=np.mean(token,0).tolist(),examples=example,layouts=ids.tolist())
    (dest/'pilot.json').write_text(json.dumps(d,indent=2)+'\n');print('print',qualified,v[...,0].min((1,2)),d['token_accuracy'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);run(p.parse_args().home.resolve())
