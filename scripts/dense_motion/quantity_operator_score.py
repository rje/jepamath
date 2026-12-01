"""Evaluate learned, shuffled and supplied updates on physical endpoints and grounded cards."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_card_binding import CARDS, balanced_weights, credit, load
from dense_motion.quantity_operator_fit import AffineUpdate, Update, read_events, read_stocks

METHODS=('proper','shuffled','supplied','unchanged')


def memories(home):
    ids,emb=load(home/'quantity-sign-held-demos')
    cards=json.loads((home/'quantity-sign-confirmation/assignments.json').read_text())
    values=[];blocks=[];cells=[];labels=[]
    for lesson in cards:
        i,j=[int(np.flatnonzero(ids==lesson[k])[0]) for k in ('first','second')]
        rank=lesson['rank']
        order=np.array([CARDS.index(name) for name in lesson['cards_for_quantities']])
        means=(emb[i,rank::2,0,:,2]+emb[j,rank::2,0,:,2])/2
        values.append(means[np.argsort(order)])
        labels.append(order);blocks.append(i//2);cells.append((ids[i]%1000000)//10000)
    return np.array(values),np.array(labels),np.array(blocks),np.array(cells)


def aggregate(scores, joint, weights, valid):
    norm=weights/((weights*valid).sum(axis=tuple(range(1,weights.ndim)),keepdims=True))
    axes=tuple(range(1,weights.ndim))
    base_axes=tuple(range(valid.ndim))
    avg=scores.sum(axis=base_axes)/valid.sum()
    both=joint.sum(axis=base_axes)/valid.sum()
    draws=np.tensordot(norm,scores,axes=(axes,base_axes))
    paired=np.tensordot(norm,joint,axes=(axes,base_axes))
    ci=np.quantile(draws,[.025,.975],axis=0);pci=np.quantile(paired,[.025,.975],axis=0)
    diff=draws[...,0].mean(-1)-draws[...,1].mean(-1)
    return dict(scores=avg.tolist(),joint=both.tolist(),interval=ci.tolist(),joint_interval=pci.tolist(),
                mean_gain=(avg[...,0].mean(-1)-avg[...,1].mean(-1)).tolist(),
                gain_interval=np.quantile(diff,[.025,.975],axis=0).tolist())


@torch.inference_mode()
def evaluate(root,stocks,events,out,affine=False):
    torch.set_num_threads(1);home=root.parent
    states,ids,starts=read_stocks(stocks);dem,eids=read_events(events)
    layouts=np.unique(ids);lc=(layouts%1000000)//10000
    mem,labels,blocks,cells=memories(home)
    nb=max(blocks)+1
    ys=np.zeros((len(layouts),3,2,3,4))
    pj=np.zeros((len(layouts),3,2,4))
    card=np.zeros((len(layouts),nb,2,3,4));cj=np.zeros((len(layouts),nb,2,4))
    nphysical=np.zeros((len(layouts),3));ncard=np.zeros((len(layouts),nb))
    foils={};foil_ends=np.zeros((len(layouts),2,3,4));foil_joint=np.zeros((len(layouts),2,4));nf=np.zeros(len(layouts))
    if (stocks/'foil-admission.json').exists():
        assert json.loads((stocks/'foil-admission.json').read_text())['adequate']
        for ident in layouts:
            with np.load(stocks/'foils'/f'{ident}.npz') as z:
                with np.load(stocks/'vectors'/f'{ident}.npz') as original:
                    foils[int(ident)]=[(z['emb'][k],bool(z['valid'][k])) for k in np.flatnonzero(original['valid'][-2:])]
    for s in (0,1):
        rank={}
        models=[]
        for method in METHODS[:2]:
            model=AffineUpdate() if affine else Update();model.load_state_dict(torch.load(root/'results'/f'{s}-{method}.pt',weights_only=True,map_location='cpu'))
            models.append(model.eval())
        e=torch.from_numpy(dem[:,:,:,s]);a=e[:,:,0];b=e[:,:,1]
        for options,ident,start in zip(states[:,:,s],ids,starts,strict=True):
            lay=int(np.searchsorted(layouts,ident));loc=start-2
            q=torch.from_numpy(options[1]).expand_as(a)
            pred=torch.stack([model(a,b,q) for model in models]+[q+b-a,q],dim=2).numpy().astype('d')
            dist=((pred[:,:,:,None]-options)**2).sum(-1)
            choices=credit(dist,3)
            hit=choices[:,np.arange(3),:,np.arange(3)].transpose(1,0,2)
            ys[lay,loc,s]+=hit.mean(0)
            pj[lay,loc,s]+=(hit[:,0]*hit[:,2]).mean(0)
            if s==0:nphysical[lay,loc]+=1
            if start!=4:continue
            if foils:
                k=rank.get(ident,0);rank[ident]=k+1
                foil,valid=foils[ident][k]
                if valid:
                    opt=np.concatenate((foil[None,s],options),axis=0)
                    distance=((pred[:,:,:,None]-opt)**2).sum(-1)
                    answers=credit(distance,3)[:,np.arange(3),:,np.arange(1,4)].transpose(1,0,2)
                    foil_ends[lay,s]+=answers.mean(0);foil_joint[lay,s]+=(answers[:,0]*answers[:,2]).mean(0)
                    if s==0:nf[lay]+=1
            for lesson in np.flatnonzero(cells!=lc[lay]):
                candidates=mem[lesson,:,s]
                # Squared distances share the prediction norm across candidate cards.
                dist=(candidates*candidates).sum(-1)-2*np.einsum('eamf,kf->eamk',pred,candidates,optimize=True)
                ch=credit(dist,3)
                hit=ch[:,np.arange(3),:,labels[lesson,1:4]].transpose(1,0,2)
                bl=blocks[lesson]
                card[lay,bl,s]+=hit.mean(0)
                cj[lay,bl,s]+=(hit[:,0]*hit[:,2]).mean(0)
                if s==0:ncard[lay,bl]+=1
    rng=np.random.default_rng(704)
    wl=balanced_weights(lc,rng)
    wb=balanced_weights(np.array([cells[np.flatnonzero(blocks==v)[0]] for v in range(nb)]),rng)
    results={}
    for k in range(3):
        count=nphysical[:,k];v=count>0;den=np.maximum(count,1)
        results[str(k+2)]=aggregate(ys[:,k]/den[:,None,None,None],pj[:,k]/den[:,None,None],wl,v)
    den=np.maximum(ncard,1);v=ncard>0
    signs=aggregate(card/den[...,None,None,None],cj/den[...,None,None],wl[:,:,None]*wb[:,None,:],v)
    checks=dict(physical=all((np.array(results[str(k)]['scores'])[...,0]>=.75).all() for k in (3,4)),
        card=bool((np.array(signs['scores'])[...,0]>=.75).all()),
        joint=all((np.array(z['joint'])[...,0]>=.65).all() for z in (results['3'],results['4'],signs)),
        gain=bool((np.array(results['4']['mean_gain'])>=.10).all() and (np.array(results['4']['gain_interval'])[0]>0).all()))
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'layout-scores.npz',physical=ys,joint=pj,physical_n=nphysical,card=card,card_joint=cj,card_n=ncard,layouts=layouts,event_ids=eids)
    data=dict(qualified=all(checks.values()),checks=checks,methods=METHODS,
        axes='seed, action (departure, unchanged, arrival), method',physical=results,signs=signs,
        layouts=len(layouts),events=len(eids),stocks={str(n):int((starts==n).sum()) for n in (2,3,4)})
    if foils:
        den=np.maximum(nf,1)
        data['foil']=aggregate(foil_ends/den[:,None,None,None],foil_joint/den[:,None,None],wl,nf>0)
        data['foil_stocks']=int(nf.sum())
        if affine:
            data['checks']['foil']=bool((np.array(data['foil']['scores'])[...,0]>=.75).all())
            data['qualified']=all(data['checks'].values())
    (out/'scores.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','stocks','events','out'):p.add_argument(k,type=Path)
    p.add_argument('--affine',action='store_true');a=p.parse_args();evaluate(a.root.resolve(),a.stocks.resolve(),a.events.resolve(),a.out.resolve(),a.affine)
