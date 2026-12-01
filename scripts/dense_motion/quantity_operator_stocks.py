from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,json
import numpy as np
from scipy.ndimage import label
from resize_lesson.render import build,scene,episode,RustBackend,jepamath_engine,downsample,Reject

def render_states(base,row,order_seed,removals,keep,empty,source,*,order=None):
    center=np.array(base.scene.box.center)
    rr=row['r0']
    if order is None:order=np.random.default_rng(order_seed).permutation(len(rr))
    else:np.testing.assert_array_equal(np.sort(order),np.arange(len(rr)))
    sims=[]
    sampled=(0,4,8,12,16)
    radii=np.linspace(row['r0'],row['r1'],17)
    for removed in removals:
        for t in sampled:
            items=[(center+x,r,'box') for j,(x,r) in enumerate(zip(np.array(row['xy'])[t],radii[t],strict=True)) if j not in order[:removed]]
            sim=RustBackend(episode(base,'moving target',items),None);sim.step_to(.75);sims.append(sim.eng)
    rgb,seg=jepamath_engine.render_batch(sims);frames=downsample(rgb,128).reshape(len(removals),5,128,128,3)
    if 0 in removals:np.testing.assert_array_equal(frames[removals.index(0)],source)
    reason=''
    for j,(im,ids) in enumerate(zip(frames.reshape(-1,128,128,3),seg,strict=True)):
        n=len(rr)-removals[j//5];small=ids[::ids.shape[0]//128,::ids.shape[1]//128]
        mask=(abs(im.astype('i2')-empty).max(-1)>10)&keep
        cc,_=label(mask,np.ones((3,3)));components=set(np.flatnonzero(np.bincount(cc.ravel())[1:]>=3)+1)
        if len(components)!=n:reason='foreground separation';break
        assigned=[]
        for body in range(1,n+1):
            core=(small==body)&keep
            if core.sum()<8:reason='insufficient visible core';break
            owners=set(np.unique(cc[core]))&components
            if len(owners)!=1:reason='ambiguous separation';break
            assigned.extend(owners)
        if reason:break
        if set(assigned)!=components:reason='shared visible component';break
    return frames,reason

def stage(args):
    root,bank,c,k=args;ident=bank*1000000+10000*c+k;p=root/'films'/f'{ident}.npz';bad=p.with_suffix('.rejected')
    if p.exists() or bad.exists():return
    try:data,meta,movies=build(ident,c,True,stock_counts=(2,2,3,3,4,4,5,5))
    except Reject as exc:bad.write_text(str(exc));return
    base=scene(ident,c);keep=data['box'].repeat(8,0).repeat(8,1)&~data['hopper']
    films=[];reasons=[]
    for stock in range(2,8):
        frames,reason=render_states(base,meta['meta'][stock],[bank,ident,stock],(2,1,0),keep,data['empty'],movies[stock][1][::4])
        films.append(frames);reasons.append(reason)
    tmp=p.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,frames=films,reason=reasons,empty=data['empty'],box=data['box'],hopper=data['hopper'],ring=data['ring']);tmp.replace(p)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);parser.add_argument('bank',type=int);parser.add_argument('per_cell',type=int);a=parser.parse_args()
    root=a.root.resolve();(root/'films').mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(8) as pool:list(pool.map(stage,[(root,a.bank,c,k) for c in range(4) for k in range(a.per_cell)]))
    paths=sorted((root/'films').glob('*.npz'));bad={p.stem:p.read_text() for p in (root/'films').glob('*.rejected')}
    assert len(paths)+len(bad)==4*a.per_cell
    count=np.zeros(3,int);fail={}
    for p in paths:
        with np.load(p) as z:r=z['reason']
        count+=(r=='').reshape(3,2).sum(1)
        if any(r!=''):fail[p.stem]=[str(v) for v in r]
    (root/'admission.json').write_text(json.dumps(dict(adequate=bool(min(count)>=6*a.per_cell),first_draws=4*a.per_cell,layouts=len(paths),stocks=count.tolist(),layout_rejections=bad,stock_rejections=fail),indent=2)+'\n')
