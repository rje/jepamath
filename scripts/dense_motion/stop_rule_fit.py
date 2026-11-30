"""Fit a conditional linear choice over a scored hierarchy using filmed pair agreement."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from dense_motion.passive_contact_fit import save,verify

SHAPE_WIDTH=41
LOCK='stop-choice-lock.json'
GRID=np.arange(-8.,8.01,.25)


def teach_choice(row):
    best=np.flatnonzero(row['cost']==row['cost'].min())
    return best[np.abs(best-row['zero']).argmin()]


def prepare(root,teacher_prefix='stop-teacher',lock_name=LOCK):
    from dense_motion.localized_probes import read
    home=root.parent
    dest=root/'upload';dest.mkdir(exist_ok=True)
    sets=[[],[]];stats={};gates=[True,True];grid_loss=np.zeros((2,len(GRID)))
    for motion in ('radial','lateral'):
        pack=home/f'{teacher_prefix}-511-{motion}';counts={};inform=np.zeros(2,int)
        eligible=[[],[]];verified=0
        for c,rank in np.ndindex(4,24):
            ident=511000000+c*200000+rank*1000;path=pack/f'{ident}.pkl.gz'
            if not path.exists():
                assert path.with_name(f'{ident}.rejected').exists()
                continue
            rows=read(path);verified+=1;layout={};train=[[],[]]
            for (s,q,t,d,w),row in rows.items():
                costs=row['cost'];best=teach_choice(row)
                bits=[row['right'][row['zero']],row['right'][best],row['right'].any()]
                key=f'{s}_{q}';layout[key]=layout.get(key,np.ones(3,bool)) & bits
                if costs.max()==costs.min():continue
                assert row['region_pairs']>0 and len(costs)==len(row['cut'])+1
                target=(costs==costs.min());index=(row['cut'][:,None]>GRID).sum(0)
                train[s].append((row['x'],target,costs[index]/row['region_pairs']))
                if row['part_count']==4 and row['physical_count'] in (2,3):inform[s]+=1
            for key,v in layout.items():counts[key]=counts.get(key,np.zeros(3,int))+v
            for s,bank in enumerate(train):
                if bank:eligible[s].append(bank)
        for s,banks in enumerate(eligible):
            for bank in banks:
                weight=.5/len(banks)/len(bank)
                for x,y,loss in bank:
                    sets[s].append((x,y,weight));grid_loss[s]+=weight*loss
            if motion=='lateral':
                original,taught,oracle=counts[f'{s}_1']
                gates[s] &= bool(taught-original>=6 and taught>=.9*oracle and inform[s]>=100)
            gates[s] &= verified>=90
        stats[motion]=dict(verified=verified,eligible_layouts=[len(v) for v in eligible],
                           informative_four_part_intermediate=inform.tolist(),complete={k:v.tolist() for k,v in counts.items()})
    global_cut=[]
    for s,bank in enumerate(sets):
        order=sorted(range(len(GRID)),key=lambda i:(round(grid_loss[s,i],12),abs(GRID[i]),GRID[i]))
        global_cut.append(float(GRID[order[0]]))
        count=len(bank);width=bank[0][0].shape[1];max_states=max(len(x) for x,_,_ in bank)
        x=np.zeros((count,max_states,width),np.float32);target=np.zeros((count,max_states),np.float32)
        valid=np.zeros((count,max_states),bool);weight=np.zeros(count,np.float64)
        for j,(v,y,w) in enumerate(bank):
            n=len(v);x[j,:n]=v;valid[j,:n]=True;target[j,:n]=y/y.sum();weight[j]=w
        assert np.isclose(weight.sum(),1.) and np.allclose(target.sum(1),1.)
        np.savez_compressed(dest/f'{s}.npz',x=x,valid=valid,target=target,weight=weight)
    quality=dict(arms=stats,global_cutoffs=global_cut,teacher_gates=gates)
    (root/'quality.json').write_text(json.dumps(quality,indent=2)+'\n')
    if all(gates):
        lock={f'{s}.npz':hashlib.sha256((dest/f'{s}.npz').read_bytes()).hexdigest() for s in (0,1)}
        Path(__file__).with_name(lock_name).write_text(json.dumps(lock,indent=2)+'\n')
    return quality


def fit(root,out,lock_name=LOCK):
    verify(root,lock_name);out.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        with np.load(root/f'{s}.npz') as z:
            x=torch.as_tensor(z['x'],device='cuda',dtype=torch.float64)
            valid=torch.as_tensor(z['valid'],device='cuda')
            y=torch.as_tensor(z['target'],device='cuda',dtype=torch.float64)
            mass=torch.as_tensor(z['weight'],device='cuda')
        for j,(name,width) in enumerate((('shape',SHAPE_WIDTH),('full',x.shape[-1]))):
            path=out/f'{s}-{name}.pt'
            if path.exists():continue
            logits_weight=torch.zeros(width,device='cuda',dtype=torch.float64,requires_grad=True)
            opt=torch.optim.LBFGS([logits_weight],lr=1.,max_iter=400,max_eval=600,tolerance_grad=1e-8,
                                  tolerance_change=1e-13,line_search_fn='strong_wolfe')
            views=x[:,:,:width].contiguous()
            def loss():
                opt.zero_grad()
                scores=(views@logits_weight).masked_fill(~valid,-1e6)
                ce=-(y*scores.log_softmax(1)).sum(1)@mass
                l=ce+.0005*logits_weight.square().sum()
                l.backward();return l
            initial=float(loss().detach())
            opt.step(loss)
            final=float(loss().detach());grad=float(logits_weight.grad.abs().max())
            assert np.isfinite(final) and final<=initial and grad<1e-5
            save(path,dict(weight=logits_weight.detach().cpu(),initial=initial,final=final,gradient=grad))
            print('stop_choice_step',2*s+j+1,s,name,initial,final,grad,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','train'));p.add_argument('root',type=Path);p.add_argument('out',nargs='?',type=Path)
    p.add_argument('--wider',action='store_true');a=p.parse_args()
    lock='wider-stop-choice-lock.json' if a.wider else LOCK
    if a.mode=='prepare':prepare(a.root,"stop-extra-teacher" if a.wider else "stop-teacher",lock)
    else:fit(a.root,a.out,lock)
