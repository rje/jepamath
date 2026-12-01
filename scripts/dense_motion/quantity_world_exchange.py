"""Use different visual worlds to ground roles of the same worked-sign question."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import label,maximum_filter
from dense_motion.quantity_density_exam import load_model
from dense_motion.quantity_union_banks import collect
from dense_motion.quantity_worked_exam import setup,examine


@torch.inference_mode()
def tray_layout(args):
    home,i,bank_id=args;torch.set_num_threads(1)
    bank=home/f'quantity-binary-{bank_id}';dest=bank/'values'/f'{i}.npz'
    if dest.exists():return
    with np.load(bank/f'{i}.npz') as z:
        keep=z['box'].repeat(8,0).repeat(8,1)&~z['hopper'];blank=z['empty'];parts=z['operands']
        clips=dict(left=parts[:6,0],right=parts[:6,1],union=z['unions'][:6],larger=np.stack([z['unions'][6],z['eight']]))
    out={}
    for role,movies in clips.items():
        im=(movies if bank_id==798 else movies[:,[0,-1]]).reshape(-1,128,128,3)
        signal=(abs(im.astype('i2')-blank).max(-1)*keep).clip(0,48).astype('f')/48
        seeds=[]
        for s in range(2):
            net=load_model(home/'quantity-context-density','context',s)
            maps=net(torch.from_numpy(signal)[:,None]).square()[:,0].numpy()
            counts=np.array([label((m>=.4)&(maximum_filter(m,5)==m),np.ones((3,3)))[1] for m in maps])
            if bank_id==798:counts=np.repeat(np.median(counts.reshape(-1,5),axis=1),2)
            seeds.append(counts)
        out[role]=np.array(seeds).T.reshape(len(movies),2,2)
    np.savez_compressed(dest,**out)


def run(home,median=False):
    bank_id=798 if median else 792
    src=home/('quantity-movie-votes' if median else 'quantity-context-density')/'independent'
    gate=src/'operation/decision.json'
    if not gate.exists() or not json.loads(gate.read_text())['qualified']:return
    collect(home,bank_id);bank=home/f'quantity-binary-{bank_id}';ad=json.loads((bank/'admission.json').read_text())
    if not ad['qualified']:return
    (bank/'values').mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:list(pool.map(tray_layout,[(home,i,bank_id) for i in ad['selected']]))
    quad,tray=setup(home,bank_id)
    if median:
        with np.load(src/'tile-frames.npz') as z:
            assert len(z['ids'])==24
            per=np.repeat(np.median(z['localization'][:,0,...,1],axis=3,keepdims=True),2,axis=3)
    else:
        files=sorted((src/'tile').glob('*.npz'));assert len(files)==24
        per=[]
        for f in files:
            with np.load(f) as z:per.append(z['localization'][0,...,1].reshape(7,2,2,2))
    per=np.array(per);tiles=[];rng=np.random.default_rng(bank_id)
    for i in range(12):
        raw=per[2*i:2*i+2,:,i%2].mean(axis=(0,2));order=rng.permutation(7)
        memory=raw[np.argsort(order)];tiles.append(memory[order])
    tiles=np.array(tiles);root=home/('quantity-world-exchange-median' if median else 'quantity-world-exchange');root.mkdir(exist_ok=True)
    passes=[]
    for name,which in [('tray-demo-tile-operands',(0,1,1,0)),('tile-demo-tray-operands',(1,0,0,1)),
                       ('tray-demo-mixed-operands',(0,0,1,0)),('tile-demo-mixed-operands',(1,1,0,1))]:
        roles=[tiles[quad[:,r]] if w else tray[r] for r,w in enumerate(which)]
        examine(home,bank_id,data=(quad,roles),dest=root/name)
        passes.append(json.loads((root/name/'decision.json').read_text())['qualified'])
    (root/'decision.json').write_text(json.dumps(dict(qualified=all(passes),panel_pass=passes),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('--median',action='store_true');a=p.parse_args();run(a.home.resolve(),a.median)
