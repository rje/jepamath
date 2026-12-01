"""Bind printed signed terms to physically observed balances and compare written sums."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from dense_motion.quantity_balance_films import make
from dense_motion.quantity_print_exam import net, matching
from dense_motion.quantity_printed_signs import NUM, encode, patch, reference

MAG = ['0', *NUM]
SIGN = ['+', '−']
VALUES = np.arange(-10, 11)
BASE = [(a,b) for a,b in itertools.product(VALUES, repeat=2) if abs(a)+abs(b)<=10]
CANCEL = [(a,-a) for a in VALUES if abs(a)>5]
QUERIES = np.array(BASE+CANCEL)
METRICS = ['both dictionaries correct', 'zero or cancellation', 'magnitude four to ten']
METHODS = ['tracked print and pairing', 'given print addresses', 'ignore changed dictionary', 'shuffled transitions']


def dictionary(rng):
    mags=reference(rng,MAG); signs=reference(rng,SIGN)
    magnitude=np.r_[0,rng.permutation(10)+1]
    handed=rng.permutation(2)
    k=rng.integers(1,4,size=2);common=rng.integers(1,6,size=2)
    return dict(mag=mags, sign=signs, magnitude=magnitude, hand=handed, k=k, common=common)


def printed(rng,face,d):
    cards=[];mag=[];sign=[];labels=[]
    for value in VALUES:
        m=d['magnitude'][abs(value)]
        idx=d['hand'][int(value<0)]
        card=Image.new('L',(112,48),255)
        if value:card.paste(patch(rng,SIGN[idx],face),(0,0))
        card.paste(patch(rng,MAG[m],face),(56,0))
        sign.append(encode(card.crop((0,0,56,48))));mag.append(encode(card.crop((56,0,112,48))))
        labels.append((idx if value else -1,m))
        cards.append(card)
    return dict(card=cards,m=np.stack(mag),s=np.stack(sign),labels=np.array(labels))


def addresses(cards,d,model,given):
    if given:return cards['labels'].T
    def decode(key,images):
        order,ref=d[key]
        at=matching(ref,images,model)
        return np.where(at>=0,order[at],-2)
    s=decode('sign',cards['s']);m=decode('mag',cards['m'])
    s=np.where(cards['s'].any((1,2)),s,-1)
    return s,m


def interpret(d,addr,deck,starts,transform,reverse=False):
    signs,mags=addr
    stock=deck[:,0];empty=deck[0]
    # Each dictionary supplies a worked physical state and an isolated magnitude card per sign.
    hand=d['hand'][::-1] if reverse else d['hand']
    side=np.full(2,-1)
    for which,tag in enumerate(hand):
        k=d['k'][tag];common=d['common'][tag]
        xy=(common+k,common) if which==0 else (common,common+k)
        worked=transform(starts[11*xy[0]+xy[1]])
        examples=np.array([deck[k],deck[k][::-1]])
        ds=abs(transform(examples)-worked)
        if (ds==ds.min()).sum()==1:side[tag]=ds.argmin()
    read=np.argsort(d['magnitude'])[np.maximum(0,mags)]
    placement=side[np.maximum(signs,0)]
    valid=(mags>=0)&(((read==0)&(signs==-1))|((read>0)&(signs>=0)&(placement>=0)))
    pairs=np.column_stack([stock[read],np.full(len(read),empty[1])])
    pairs=np.where((placement==1)[:,None],pairs[:,::-1],pairs)
    return transform(pairs)-transform(empty),valid


def controls(home,seed):
    out=[]
    for arm in ('pairing','unpaired'):
        ck=torch.load(home/'quantity-two-worlds/results'/f'{seed}-{arm}.pt',weights_only=True,map_location='cpu')
        w=ck['net']['weight'].numpy()[0]/5
        out.append((lambda xy,w=w:xy@w,ck['coef'].numpy()))
    return out


@torch.inference_mode()
def exam(home,bank):
    if bank==958 and not json.loads((home/'quantity-sign-956/print-balance.json').read_text())['qualified']:return
    out=home/f'quantity-sign-{bank}'
    if not (out/'balance-films.npz').exists():make(home,bank,False)
    with np.load(out/'balance-films.npz') as f:decks,orders,starts=[f[k] for k in ('deck','deck_order','start')]
    rng=np.random.default_rng(bank)
    nets=[net(home/'quantity-print-fit/results',s,'tracked') for s in (0,1)]
    models=[controls(home,s) for s in (0,1)]
    hits=np.full((24,2,2,4,len(QUERIES),2),False)
    a,b=QUERIES.T
    for board in range(24):
        roles=[6*c+int(rng.integers(6)) for c in rng.permutation([j for j in range(4) if j!=board//6])]
        ds=[dictionary(rng) for _ in roles];order=rng.permutation(21)
        for face in (0,1):
            scans=[printed(rng,face,d) for d in ds]
            # Fixed-slot expressions are assembled from the same printed cards in both lessons.
            # Slot segmentation is supplied, so each physical crop is encoded once and reused.
            if board==0:
                sample=Image.new('L',(280,48),255)
                for x,img in [(0,scans[0]['card'][16]),(112,patch(rng,'+',face)),(168,scans[1]['card'][7])]:
                    sample.paste(img,(x,0))
                sample.save(out/f'query-{face}.png')
            for s in (0,1):
                addresses_by_method=[[addresses(img,d,nets[s],given) for img,d in zip(scans,ds)] for given in (False,True)]
                for method in range(4):
                    transform,coef=models[s][int(method==3)]
                    addr=addresses_by_method[int(method==1)]
                    def term(role,reverse=False):
                        j=roles[role]
                        deck=decks[j,np.argsort(orders[j])[10:],s]
                        return interpret(ds[role],addr[role],deck,starts[j,:,s],transform,reverse)
                    y,vy=term(1);ans,va=term(2)
                    for flip in (0,1):
                        x,vx=term(0,bool(flip and method!=2))
                        pred=x[a+10]*coef[0]+y[b+10]*coef[1]+coef[2]
                        dist=abs(pred[:,None]-ans[order]);nearest=dist==dist.min(1,keepdims=True)
                        correct=VALUES[order[nearest.argmax(1)]]==(b-a if flip else a+b)
                        hits[board,face,s,method,:,flip]=correct&(nearest.sum(1)==1)&vx[a+10]&vy[b+10]&va.all()
    both=(a!=0)&(b!=0)&(abs(a)+abs(b)<=10)
    z=(a+b==0)|(a==0)|(b==0);held=both&((abs(a)>=4)|(abs(b)>=4))
    measures=np.stack([hits[...,both,:].all(-1).mean(-1),hits[...,z,0].mean(-1),hits[...,held,:].all(-1).mean(-1)],axis=-1)
    palette=measures.reshape(4,6,2,2,4,3).mean(1)
    v=palette[[1,3]]
    passed=(v[...,0,:2].min()>=.95 and min((v[...,0,0]-v[...,m,0]).min() for m in (2,3))>=.25)
    summary=dict(qualified=bool(passed),axes='palette,font,seed,method,metric',methods=METHODS,metrics=METRICS,
                 by_palette=palette.tolist(),means=measures.mean(0).tolist(),questions=len(a),paired_questions=int(both.sum()),
                 zero_questions=int(z.sum()),layouts=24,physical_banks=roles)
    summary.pop('physical_banks')
    (out/'print-balance.json').write_text(json.dumps(summary,indent=2))
    np.savez_compressed(out/'print-balance.npz',hits=hits,queries=QUERIES)
    print(bank,passed,'worst held by method/metric',v.min((0,1,2)).tolist(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('banks',type=int,nargs='+');args=p.parse_args()
    for n in args.banks:exam(args.home.resolve(),n)
