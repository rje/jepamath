"""Read only observed cap proposals and their relative displacement before and after a perturbation."""
from pathlib import Path
from collections import Counter
import argparse,json
import numpy as np
import torch
from dense_motion.striped_rigid import build,Reject,window,color_core,spacing,load,partition,draws,describe


@torch.inference_mode()
def cache(root,c):
    nets=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    data={};bad=Counter();ids=[]
    for rank in range(16):
        for at in range(500):
            sid=397000000+c*200000+rank*1000+at
            try:z=build(sid,c,rank,intervention=True);break
            except Reject as e:bad[str(e)]+=1
        else:raise RuntimeError((c,rank,bad))
        ids.append(sid)
        if rank==0:np.savez_compressed(root/f'example-{c}.npz',**z)
        keep=window(z)
        for mode,views in [('ordinary',z['images'][1:]),('control',z['intervention'])]:
            ims=views[:,[0,2,4]].reshape(6,128,128,3)
            medians=[color_core(v,z['closed'])[2] for v in views[:,0]]
            changes=abs(ims.astype(np.int16)-z['closed']).max(-1)>10
            scores=np.array([spacing(im,medians[j//3],keep&ch) for j,(im,ch) in enumerate(zip(ims,changes,strict=True))]).reshape(2,3)
            data.setdefault(mode+'_pixels',[]).append(scores)
            for s,h in enumerate(nets):
                out=[]
                for logits,ch in zip(h(torch.from_numpy(ims.copy())).numpy(),changes,strict=True):
                    p=partition(logits,keep)[0]
                    p=p[(p&ch).sum((1,2))>=.5*p.sum((1,2))]
                    centers=[np.mean(np.argwhere(m),axis=0) for m in p]
                    out.append(np.linalg.norm(centers[1]-centers[0]) if len(centers)==2 else np.nan)
                data.setdefault(mode+'_'+str(s),[]).append(np.reshape(out,(2,3)))
    np.savez_compressed(root/f'out-{c}.npz',**data)
    (root/f'cells-{c}.json').write_text(json.dumps(dict(ids=ids,rejected=dict(bad)))+'\n')


def summary(root):
    rd=draws(4,16,397408)
    data={}
    for c in range(4):
        with np.load(root/f'out-{c}.npz') as z:
            for k,v in z.items():data.setdefault(k,[]).extend(v)
    result={};gate={}
    for k,x in data.items():
        x=np.array(x)
        out={}
        for name,first,last in [('early',0,1),('late',1,2),('end',0,2)]:
            d=x[:,:,last]-x[:,:,first]
            good=np.isfinite(d)
            stable=(d[:,0]<=2)&good[:,0];separate=(d[:,1]>2)&good[:,1]
            out[name]=dict(coverage=describe(good.all(1),rd),rigid=describe(stable,rd),separate=describe(separate,rd),
                           unresolved_loose=describe((d[:,1]<=2)&good[:,1],rd),joint=describe(stable&separate,rd))
        result[k]=out
        if k[-1].isdigit():
            gate[k]=out['end' if k.startswith('ordinary') else 'late']['joint'][0]>=.90
    (root/'summary.json').write_text(json.dumps(dict(systems=result,gates=gate,qualify=all(gate.values())),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('--cell',type=int)
    a=p.parse_args()
    if a.cell is None:summary(a.root)
    else:cache(a.root,a.cell)
