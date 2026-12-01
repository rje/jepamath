"""Test whether a demonstrated one-object displacement transfers to another grounded sign."""
import argparse,json
from pathlib import Path
import numpy as np
from dense_motion.quantity_card_binding import CARDS,credit,balanced_weights,load


def differences(before,after,query,options):
    predicted=query+after-before
    return credit(((options-predicted)**2).sum(-1),0)


def run(root,study,demos,queries):
    root.mkdir(exist_ok=True)
    if not json.loads((study/'results.json').read_text())['qualified']:return
    lessonfile=json.loads((study/'assignments.json').read_text())
    ids,d=load(demos);fresh,q=load(queries)
    dc=(ids[::2]%1000000)//10000;qc=(fresh%1000000)//10000
    active=dc[:,None]!=qc[None,:];nb=len(dc)
    # block, test layout, starting quantity, seed, modality, demonstration (-1,0,+1), raw head
    scores=np.zeros((nb,len(q),2,2,2,3,3))
    paired=np.zeros((nb,len(q),2,2,2,3))
    reversed_response=np.zeros_like(paired)
    for lesson in lessonfile:
        ia,ib=[int(np.flatnonzero(ids==lesson[k])[0]) for k in ('first','second')]
        block=ia//2;assert ib//2==block
        rank=lesson['rank'];labels=np.array([CARDS.index(c) for c in lesson['cards_for_quantities']])
        memory=((d[ia,rank::2,0]+d[ib,rank::2,0])/2)[np.argsort(labels)]
        for j in np.flatnonzero(active[block]):
            for tr in (0,1):
                views=q[j,tr::2,1]
                for index,start in enumerate((1,2)):
                    ref=3-start
                    fields=((views[start],memory,labels),(memory[labels[start]],views,np.arange(4)))
                    for direction,(source,candidates,names) in enumerate(fields):
                        joint=np.ones((2,3));opposite=0.
                        for op in (-1,0,1):
                            choice=differences(memory[labels[ref]],memory[labels[ref+op]],source,candidates)
                            outcome=choice[names[start+op]]
                            scores[block,j,index,:,direction,op+1]+=outcome/8
                            if op:
                                joint*=outcome;opposite+=choice[names[start-op]]/2
                        paired[block,j,index,:,direction]+=joint/8
                        reversed_response[block,j,index,:,direction]+=opposite/8
    rng=np.random.default_rng(692)
    wd,wq=balanced_weights(dc,rng),balanced_weights(qc,rng)
    w=wd[:,:,None]*wq[:,None,:]*active
    w=w/w.sum((1,2),keepdims=True)
    def stats(x):
        v=x.sum((0,1))/active.sum()
        ci=np.quantile(np.tensordot(w,x,axes=((1,2),(0,1))),[.025,.975],axis=0)
        return v,ci
    rate,ci=stats(scores);joint,jci=stats(paired)
    checks=dict(identity=bool((rate[...,1,2]>=.8).all()),change=bool((rate[...,[0,2],2]>=.75).all()),both=bool((joint[...,2]>=.65).all()))
    report=dict(qualified=all(checks.values()),checks=checks,scores=rate.tolist(),interval=ci.tolist(),joint=joint.tolist(),
        joint_interval=jci.tolist(),reverse=(reversed_response.sum((0,1))/active.sum()).tolist(),lessons=len(lessonfile),test_layouts=len(fresh),
        axes='starting stock (3,4), detector seed, modality (inventory to card, card to inventory), demonstration (-1,0,+1), head (before pairing, shuffled, paired)')
    (root/'results.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('root','study','demos','queries'):p.add_argument(name,type=Path)
    a=p.parse_args();run(**vars(a))
