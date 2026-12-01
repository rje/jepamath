"""Predict an unobserved group removal from intact movies and independently grounded cards."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import label
from dense_motion.quantity_density_exam import load_model
from dense_motion.quantity_equal_groups import materials
from dense_motion.quantity_flat_exam import decks
from dense_motion.quantity_group_exam import partition
from dense_motion.quantity_group_lessons import tracks_from_maps
from dense_motion.quantity_worked_fit import network


def generate(args):
    root,cell,k,bank=args;ident=bank*1000000+10000*cell+k;rng=np.random.default_rng([bank,cell,k]);blocks={}
    removal=np.random.default_rng([ident,140])
    for n in (6,8):
        result=materials(rng,n,cell,removal)
        if result is None:return None
        blocks[f'full{n}'],blocks[f'reduced{n}'],blocks['empty']=result
    np.savez_compressed(root/f'{ident}.npz',**blocks)
    return ident


def credit(y,options,targets):
    dist=abs(y[:,None]-options);best=dist==dist.min(axis=1,keepdims=True)
    return best[:,targets-2]/best.sum(axis=1)


METHODS=['inferred groups','shuffled groups','repeat still','remove one','supplied subtraction','true group size']


@torch.inference_mode()
def run(home,refine=False,reliability=False,expanded=False):
    if expanded and not reliability:raise ValueError("retention uses the larger reliability bank")
    if reliability and not refine:raise ValueError("reliability requires frozen refined centers")
    bank=814 if reliability else (812 if refine else 808)
    quota,draw_count=(24,36) if reliability else (6,12)
    gate=home/('quantity-group-refined' if refine else 'quantity-group-lessons')/'independent/decision.json'
    if not gate.exists() or not json.loads(gate.read_text())['qualified']:return
    root=home/('quantity-group-remains-refined' if refine else 'quantity-group-remains');
    if reliability:root=home/'quantity-group-reliability'
    root.mkdir(exist_ok=True)
    dest=home/'quantity-high-stock/retention' if expanded else root
    dest.mkdir(parents=True,exist_ok=True)
    if expanded:
        ids=json.loads((root/'decision.json').read_text())['layouts']
    else:
        with ProcessPoolExecutor(4) as pool:draws=list(pool.map(generate,[(root,c,k,bank) for c in range(4) for k in range(draw_count)]))
        ids=[i for c in range(4) for i in [v for v in draws[c*draw_count:(c+1)*draw_count] if v is not None][:quota]]
    if len(ids)!=4*quota:
        (dest/'decision.json').write_text(json.dumps(dict(qualified=False,reason='physical admission',layouts=ids))+'\n');return
    torch.set_num_threads(1)
    with np.load(home/'quantity-movie-votes/independent/tile-frames.npz') as z:
        v=np.repeat(np.median(z['localization'][:,0,...,1],axis=3,keepdims=True),2,axis=3)
        mem,_,order,cells=decks(v,z['area'],z['ids'],bank)
    cards=mem[np.arange(len(mem))[:,None],order];all_hits=[];joint=[];examples=[]
    for ident in ids:
        cell=ident%1000000//10000
        pairs=np.array([(j,k) for j in range(len(cards)) for k in range(len(cards)) if len({cell,cells[j],cells[k]})==3])
        demo,options=cards[pairs[:,0]],cards[pairs[:,1]]
        hit=np.zeros((2,2,2,len(METHODS),len(pairs)))
        with np.load(root/f'{ident}.npz') as z:
            for a,n in enumerate((6,8)):
                clips=z[f'full{n}'];reduced=z[f'reduced{n}'];empty=z['empty']
                signal=abs(clips.astype('i2')-empty).max(-1).clip(0,48).astype('f')/48
                for seed in (0,1):
                    heat=load_model(home/('quantity-high-stock' if expanded else 'quantity-context-density'),'context',seed)(torch.tensor(signal.reshape(-1,1,128,128))).square()[:,0].numpy().reshape(2,5,128,128)
                    model_state=torch.load(home/'quantity-worked-operation/results'/f'{seed}-0.pt',weights_only=True,map_location='cpu')
                    net=network().eval();net.load_state_dict(model_state['net']);mu,sd=model_state['mean'],model_state['std']
                    for arm,frames in enumerate(heat):
                        endings=[label(abs(im.astype('i2')-empty).max(-1)>10,np.ones((3,3)))[1] for im in reduced[arm]]
                        assert len(set(endings))==1
                        answer=endings[0];true_size=n-answer
                        for m,method in enumerate(METHODS):
                            paths=tracks_from_maps(np.repeat(frames[:1],5,0) if m in (2,3) else frames,refine=refine)
                            if m==5:q,size=n,true_size
                            elif m==3:q,size=(len(paths) if paths is not None else 0),1
                            else:
                                pred=partition(home/'quantity-group-lessons',paths,seed,'shuffled' if m==1 else 'observed')
                                if pred is None:continue
                                sizes=np.bincount(pred)
                                if len(set(sizes))!=1:continue
                                q,size=len(pred),int(sizes[pred[0]])
                            x=np.column_stack([demo[:,[4,0,2],seed],np.full(len(pairs),q),np.full(len(pairs),size)])
                            if m==4:y=np.full(len(pairs),q-size)
                            else:y=net(torch.tensor((x-mu)/sd,dtype=torch.float32)).flatten().numpy()*sd+mu
                            opt=options[:,:,seed]
                            hit[a,seed,arm,m]=credit(y,opt,answer)
                            if ident==ids[0] and m==0:
                                examples.append(dict(total=n,seed=seed,arm=arm,group_size=size,observed_remaining=answer,choice=int(np.argmin(abs(y[0]-opt[0])))+2))
        all_hits.append(hit.mean(-1));joint.append(hit.prod(2).mean(-1))
    joint=np.array(joint);avg=joint.mean(0);per=joint.reshape(4,quota,2,2,len(METHODS)).mean(1)
    passed=bool((avg[...,0]>=.75).all() and (per[[1,3],...,0]>=.75).all() and (avg[...,0]-avg[...,1:4].max(-1)>=.25).all())
    d=dict(qualified=passed,layouts=ids,axes='physical total six/eight, seed, method',methods=METHODS,joint=avg.tolist(),
           by_palette=per.tolist(),by_arrangement=np.mean(all_hits,axis=0).tolist(),example=examples)
    if reliability:
        layout=joint[...,0];rate=layout.mean(0);n=len(layout)
        if np.isin(layout,[0,1]).all():
            z=1.959963984540054
            center=(rate+z*z/(2*n))/(1+z*z/n)
            radius=z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/(1+z*z/n)
            low,high=center-radius,center+radius
            interval='Wilson, independent layouts'
        else:
            rng=np.random.default_rng(814)
            draws=rng.integers(n,size=(10000,n))
            low,high=np.quantile(layout[draws].mean(1),[.025,.975],axis=0)
            interval='percentile bootstrap, independent layouts'
        passed=passed and bool((low>=.75).all())
        d.update(qualified=passed,interval=interval,low=low.tolist(),high=high.tolist())
        np.savez_compressed(dest/'layout-scores.npz',ids=ids,joint=joint)
    (dest/'decision.json').write_text(json.dumps(d,indent=2)+'\n')
    print('group removal',passed,avg[...,0],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('--refine',action='store_true');p.add_argument('--reliability',action='store_true');p.add_argument('--expanded',action='store_true');a=p.parse_args();run(a.home.resolve(),a.refine,a.reliability,a.expanded)
