"""Compare order-matched strong and weak grouping lessons with identical minibatches."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from dense_motion.constant_area_fit import PairReader
from dense_motion.extra_removal_fit import draw
from dense_motion.passive_contact_fit import save,verify

NAMES=('weak_only','strong_only','strong_first','mixed','late_strong')
LOCK='strength-curriculum-lock.json'


def schedule(name):
    index=np.arange(8000)
    if name=='weak_only':return np.zeros(8000,bool)
    if name=='strong_only':return np.ones(8000,bool)
    if name=='strong_first':return index<4000
    if name=='mixed':return (index<7000)&(index%7<4)
    if name=='late_strong':return (index>=3000)&(index<7000)
    raise ValueError(name)


def training_files(root,panel):
    old=root.parent/'expected-motion-groups'/str(panel)
    for f in sorted((root.parent/'early-motion-strength'/str(panel)).glob('*.npz')):
        yield old/f.name,f


def prepare(root):
    arrays=[];counts=[];coverage={}
    for p in (509,511):
        verified=0
        for weak,strong in training_files(root,p):
            with np.load(weak) as w,np.load(strong) as s:
                y=w['ref'][:,w['pairs'][:,0]]==w['ref'][:,w['pairs'][:,1]]
                np.testing.assert_array_equal(w['pairs'],s['pairs'])
                np.testing.assert_array_equal(y,s['ref'][:,s['pairs'][:,0]]==s['ref'][:,s['pairs'][:,1]])
                assert w['swaps']==s['swaps']==0
                xw,xs=w['x'].reshape(-1,17),s['x'].reshape(-1,17)
                assert xw.shape==xs.shape
                y=np.tile(y.ravel(),2).astype('f')
                assert len(xw)==len(y)
                counts.append(len(y));arrays.append((xw,xs,y))
                verified+=1
        coverage[p]=verified
    ok=min(coverage.values())>=90
    if ok:
        weak,strong,y=map(np.concatenate,zip(*arrays))
        count=np.array(counts);table=np.zeros((len(count),count.max()),int);start=0
        for i,n in enumerate(count):table[i,:n]=np.arange(start,start+n);start+=n
        dest=root/'upload';dest.mkdir(exist_ok=True);f=dest/'training.npz'
        np.savez_compressed(f,weak=weak,strong=strong,y=y,table=table,count=count)
        Path(__file__).with_name(LOCK).write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest()},indent=2)+'\n')
    (root/'quality.json').write_text(json.dumps(dict(qualifies=ok,paired_layouts=coverage),indent=2)+'\n')


def fit(root,out):
    verify(root,LOCK);out.mkdir(exist_ok=True,parents=True)
    with np.load(root/'training.npz') as d:
        bank=[torch.from_numpy(d[k]).cuda() for k in ('weak','strong')]
        y=torch.from_numpy(d['y']).cuda();table,count=d['table'],d['count']
    for s in (0,1):
        streams=[]
        for strength in (0,1):
            rng=np.random.default_rng([554200,s,strength])
            seq=np.stack([draw(rng,table,count,96) for _ in range(8000)])
            streams.append(torch.from_numpy(seq).cuda())
        for a,name in enumerate(NAMES):
            f=out/f'{s}-{name}.pt'
            if f.exists():continue
            torch.manual_seed(554100+s);model=PairReader().cuda()
            model.scale.copy_(torch.tensor([32.,16,16,4,4,16,16,4,4,*([1.]*8)],device='cuda'))
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
            selectors=schedule(name);offset=[0,0]
            for step,bit in enumerate(selectors.astype(int),1):
                idx=streams[bit][offset[bit]];offset[bit]+=1
                logits=model(bank[bit][idx])
                loss=F.binary_cross_entropy_with_logits(logits,y[idx])
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
                if step%1000==0:
                    assert torch.isfinite(loss)
                    print('curriculum_step',(len(NAMES)*s+a)*8000+step,name,float(loss.detach()),flush=True)
            save(f,model.state_dict())


@torch.inference_mode()
def score(root,panel,strong):
    from dense_motion.two_weak_probes import components
    folder=(root.parent/'early-motion-strength'/str(panel) if strong else
            root.parent/'expected-motion-groups'/str(panel) if panel in (509,511) else root/str(panel))
    n=96 if panel in (509,511) else 64
    counts=np.zeros((n,2,5),bool);clip=np.zeros_like(counts,float)
    heads=[]
    for s in (0,1):
        group=[]
        for name in NAMES:
            h=PairReader();h.load_state_dict(torch.load(root/'results'/f'{s}-{name}.pt',map_location='cpu',weights_only=True));group.append(h.eval())
        heads.append(group)
    verified=0
    for i in range(n):
        c,k=divmod(i,n//4);f=folder/f'{panel*1000000+c*200000+k*1000}.npz'
        if not f.is_file():continue
        with np.load(f) as d:x,ref,pairs=d['x'],d['ref'],d['pairs'];assert d['swaps']==0
        verified+=1
        for s,g in enumerate(heads):
            for a,h in enumerate(g):
                joins=h(torch.from_numpy(x)).numpy()>0
                observed=[]
                for t,w in np.ndindex(joins.shape[:2]):
                    _,membership=components(ref.shape[1],pairs[joins[t,w]])
                    observed.append(np.array_equal(membership[:,None]==membership,ref[w,:,None]==ref[w,None,:]))
                counts[i,s,a]=all(observed);clip[i,s,a]=np.mean(observed)
    bs=np.random.default_rng(panel).integers(n,size=(10000,n))
    gain={}
    for s in (0,1):
        for a in (0,3,4):
            diff=counts[:,s,2].astype(int)-counts[:,s,a]
            gain[f'{s}_{a}']=[int(diff.sum()),*np.quantile(diff[bs].sum(1),[.025,.975]).tolist()]
    z=dict(order=NAMES,verified=verified,complete=counts.sum(0).tolist(),per_clip=clip.mean(0).tolist(),gains=gain)
    if panel==554:z['qualifies']=bool(verified>=61 and np.all(counts[:,:,2].sum(0)>=48) and all(v[0]>=6 and v[1]>0 for v in gain.values()))
    tag='strong' if strong else 'weak'
    (root/f'{panel}-{tag}.json').write_text(json.dumps(z,indent=2)+'\n');np.savez_compressed(root/f'{panel}-{tag}-layouts.npz',counts=counts)
    return counts.sum(0)


def assess(root):
    from concurrent.futures import ProcessPoolExecutor
    from dense_motion.expected_motion_groups import render_panel
    with ProcessPoolExecutor(4) as pool:
        tasks={(p,st):pool.submit(score,root,p,st) for p in (509,511) for st in (False,True)}
        res={key:f.result() for key,f in tasks.items()}
    by=np.stack([res[p,False] for p in (509,511)])
    gain=by[:,:,2,None]-by[:,:,[0,3,4]]
    ok=bool(np.all(by[:,:,2]>=48) and np.all(gain>=0) and np.all(gain.mean(0)>=6))
    (root/'training.json').write_text(json.dumps(dict(qualifies=ok,order=NAMES,weak=by.tolist(),gains=gain.tolist()),indent=2)+'\n')
    if ok:render_panel(root,554);score(root,554,False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','train','assess'));p.add_argument('root',type=Path);p.add_argument('out',type=Path,nargs='?');a=p.parse_args()
    if a.mode=='prepare':prepare(a.root)
    elif a.mode=='train':fit(a.root,a.out)
    else:assess(a.root)
