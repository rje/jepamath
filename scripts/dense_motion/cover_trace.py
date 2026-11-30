"""Trace covered-site detection from foreground logits through object filtering."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from scipy.ndimage import binary_dilation, binary_fill_holes
from dense_motion.three_covers import build, partition, load, matched, window, hidden, FrozenModels
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe


@torch.inference_mode()
def cache(root,c):
    home=root.parent
    src=np.load(home/'four-covers/four'/f'{c}.npz')
    nets=[load(home/'thin-motion',s,'thin') for s in range(2)]
    frozen=FrozenModels(home)
    unit=np.load(home/'stock-invariance/results/directions.npz')
    out={}
    for rank,sid in enumerate(src['ids']):
        z=build(int(sid),c,rank,places=4,bare_views=True)
        ims=z['glimpses']; bare=z['bare']
        change=np.max(abs(ims.astype(np.int16)-z['closed']),axis=-1)>10
        focus=np.stack([binary_dilation(binary_fill_holes(ch),iterations=4) for ch in change])
        truth=[m[:i%2+1] for i,m in enumerate(z['truth'])]
        assert all(not (t&~f).any() for t,f in zip(truth,focus,strict=True))
        hybrid=np.where(focus[:,:,:,None],ims,bare)
        views=[('original',ims),('bare',bare),('preserved',hybrid)]
        for s,net in enumerate(nets):
            for arm,x in views:
                allregs=[]; records=[]
                for i,(pred,t,ch) in enumerate(zip(net(torch.from_numpy(x)).numpy(),truth,change,strict=True)):
                    regs=partition(pred,window(z))[0]
                    kept=regs[(regs&ch).sum((1,2))>=.5*regs.sum((1,2))]
                    allregs.append(kept)
                    raw_hit=matched(regs,t); hit=matched(kept,t)
                    fg=((pred[0]>=0)&t).sum((1,2))
                    assert np.all(~hit | (fg>0))
                    records.append([len(t),len(kept),hit.sum(),raw_hit.sum(),((~hit)&(fg<8)).sum(),
                                    ((~hit)&(fg>=8)&~raw_hit).sum(),((~hit)&raw_hit).sum(),
                                    len(kept)-hit.sum(),len(t)==len(kept) and hit.all()])
                values=np.stack([v.sum(0) for v in hidden(ims,z,s,frozen,regions=allregs)])@unit[f'resize{s}']
                # The scalar head always sees the same original RGB. Only the region source changes.
                if arm=='original':
                    np.testing.assert_allclose(values,src[f'visible{s}'][rank],atol=1e-7)
                    np.testing.assert_array_equal(np.array(records)[:,-1],src[f'complete{s}'][rank])
                key=f'{s}_{arm}'
                out.setdefault(key,[]).append(records)
                out.setdefault(key+'_values',[]).append(values)
    np.savez_compressed(root/f'out-{c}.npz',**out)


def summary(root):
    rd=draws(4,16,390913)
    data={}
    for c in range(4):
        with np.load(root/f'out-{c}.npz') as z:
            for k,v in z.items():data.setdefault(k,[]).extend(v)
    systems={}
    for s in (0,1):
        ref=np.array(data[f'{s}_original'])
        for arm in ('original','bare','preserved'):
            key=f'{s}_{arm}'
            a=np.array(data[key]); values=np.array(data[key+'_values']); truth=a[:,:,0]
            successes=a[:,:,-1].astype(bool); initial=ref[:,:,-1].astype(bool)
            systems[key]=dict(complete=describe(successes.mean(1),rd),absolute=describe((abs(values-truth)<.5).mean(1),rd),
                gain=describe((successes.astype(float)-initial).mean(1),rd),
                total_objects=int(truth.sum()),missing=int((truth-a[:,:,2]).sum()),extra=int(a[:,:,7].sum()),
                below_minimum=int(a[:,:,4].sum()),unmatched_with_foreground=int(a[:,:,5].sum()),filtered=int(a[:,:,6].sum()),
                recovered_glimpses=int((successes & ~initial).sum()),new_failures=int((~successes & initial).sum()),
                original_failures=int((~initial).sum()),total_glimpses=int(initial.size))
    (root/'summary.json').write_text(json.dumps(systems,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--cell',type=int)
    a=p.parse_args()
    if a.cell is None:summary(a.root)
    else:cache(a.root,a.cell)
