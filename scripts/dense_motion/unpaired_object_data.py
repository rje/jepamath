"""Record detector trajectories with and without a physically independent fifth region."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from dense_motion.third_group_data import build,Reject,load,window,partition


@torch.inference_mode()
def run(root,c):
    nets=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    data={'ids':[],'near':[],'distance':[]}
    rejected=Counter()
    for rank in range(16):
        near=not rank%2
        for at in range(3000):
            ident=416000000+200000*c+rank*1000+(at//1000)*60000+at%1000
            direction=(-1)**(rank//2+c)
            try:
                still=build(ident,c,rank,direction=direction,resident='stationary')
                phys=still['physical3'];distance=np.linalg.norm(phys[:,-1:]-phys[:,:4],axis=-1).min(1)
                if not np.all((distance<=12)==near):raise Reject('other distance stratum')
                moving=build(ident,c,rank,direction=direction,resident='translating')
                break
            except Reject as e:rejected[str(e)]+=1
        else:raise RuntimeError((rank,c,rejected))
        assert np.array_equal(still['movies2'],moving['movies2'])
        assert np.array_equal(still['movies3'][:,0],moving['movies3'][:,0])
        data['ids'].append(ident);data['near'].append(near);data['distance'].append(distance)
        for mode,z,n in [('absent',still,2),('stationary',still,3),('translating',moving,3)]:
            ims=z[f'movies{n}']
            data.setdefault('physical_'+mode,[]).append(z[f'physical{n}'])
            if rank<=1:np.savez_compressed(root/f'example-{c}-{rank}-{mode}.npz',movies=ims,empty=z['empty'])
            raw=ims.reshape(-1,128,128,3);delta=abs(raw.astype(np.int16)-z['empty']).max(-1)>10
            for s,net in enumerate(nets):
                loc=[]
                for logits,mask in zip(net(torch.from_numpy(raw)).numpy(),delta,strict=True):
                    rr=partition(logits,window(z))[0];rr=rr[(rr&mask).sum((1,2))>=.5*rr.sum((1,2))]
                    loc.append(np.array([np.argwhere(m).mean(0) for m in rr]).reshape(-1,2))
                pts=np.full((len(raw),max(map(len,loc)),2),np.nan)
                for j,v in enumerate(loc):pts[j,:len(v)]=v
                data[f'{s}_{mode}_{rank}']=pts.reshape(4,5,-1,2)
        print(c,rank,ident,flush=True)
    np.savez_compressed(root/f'cell-{c}.npz',**data)
    (root/f'render-{c}.json').write_text(json.dumps(dict(rejected=rejected))+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('camera',type=int)
    a=p.parse_args();run(a.root,a.camera)
