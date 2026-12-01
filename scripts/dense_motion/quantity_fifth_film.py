"""Resolve competing four-film fits through an additional enacted demonstration."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch

from dense_motion.quantity_balance_films import BalanceScene,joins
from dense_motion.quantity_join_ambiguity import all_fits
from dense_motion.quantity_path_exam import run_arm
from dense_motion.quantity_signed_print_exam import dictionary,printed,addresses
from dense_motion.quantity_print_exam import net

ARMS=('four only','one pairing','one join')


@torch.inference_mode()
def run(home,bank,exam_bank):
    torch.set_num_threads(1)
    folder=home/f'quantity-sign-{bank}';folder.mkdir(exist_ok=True)
    with np.load(home/'quantity-four-joins/upload/joins.npz') as f:original,ends=f['small_pair'],f['small_combined']
    RNG=np.random.default_rng(bank);selected={};observations=[]
    for i in range(24):
        c,k=divmod(i,6);scene=BalanceScene(home,bank,c,k,k%2==1)
        l,r=scene.stocks(*RNG.integers(1,6,2))
        start=scene.frame((l,r));u=scene.read(start,(l,r))
        l.pop();r.pop();finish=scene.frame((l,r));v=scene.read(finish,(l,r))
        a,b=joins(3)[RNG.integers(len(joins(3)))]
        x,y,z,total,clips=scene.join(a,b,5,k==0)
        assert total==a+b
        observations.append(dict(start=u.tolist(),end=v.tolist(),join=[q.tolist() for q in (x,y,z)],camera=(scene.good/scene.total).tolist()))
        if k==0:np.savez_compressed(folder/f'film-{c}.npz',first=np.concatenate(start,axis=1),last=np.concatenate(finish,axis=1),joined=clips[2])
        for seed in range(2):
            _,fits=all_fits(original[i,:,seed],ends[i,:,seed])
            assert all(r==3 for _,_,r in fits)
            for arm in range(3):
                survivors=[]
                for w,coef,_ in fits:
                    invariant=abs((u[seed]-v[seed])@w)
                    pred=coef[0]*(x[seed]@w)+coef[1]*(y[seed]@w)+coef[2]
                    join_error=abs(pred-z[seed]@w)
                    if arm==0 or (invariant if arm==1 else join_error)<=1e-7:survivors.append((w,coef))
                selected[seed,arm,i]=survivors
    ef=home/f'quantity-sign-{exam_bank}'
    with np.load(ef/'balance-films.npz') as f:tray=dict(f)
    with np.load(ef/'path-camera.npz') as f:camera=f['ranks']
    camera=np.where(camera>=0,camera,np.nan)
    from dense_motion.quantity_balance_exam import score_code
    rng=np.random.default_rng([exam_bank,950])
    reference=np.array([rng.choice([j for j in range(24) if j//6!=i//6]) for i in range(24)])
    readers=[net(home/'quantity-print-fit/results',s,'tracked') for s in (0,1)]
    unique=np.array([len(v)==1 for v in selected.values()]).reshape(24,2,3).transpose(1,2,0)
    lookup={};fits={};cache={}
    for key,rows in selected.items():
        if len(rows)!=1:continue
        w,coef=rows[0];s=key[0]
        # All retained fits are evaluated. Exact identical numerical fits can share an evaluation.
        tag=(s,*w,*coef)
        if tag not in fits:
            transform=lambda x,w=w:x@w
            eq,j=score_code(transform,coef,tray,s,reference)
            fits[tag]=(transform,coef);cache[tag]=[min(eq.mean(),j.mean()),np.zeros((2,2,2))]
        lookup[key]=tag
    sequences=np.random.SeedSequence([exam_bank,201]).spawn(24)
    for i in [*range(6,12),*range(18,24)]:
        rng=np.random.default_rng(sequences[i]);refs=[c*6+rng.integers(6) for c in rng.permutation([j for j in range(4) if j!=i//6])]
        ds=[dictionary(rng) for _ in refs];order=rng.permutation(21);menu=rng.permutation(11)
        for face in (0,1):
            scan=[printed(rng,face,d) for d in ds]
            addr=[[addresses(im,d,readers[s],False) for im,d in zip(scan,ds)] for s in (0,1)]
            for tag,model in fits.items():
                s=tag[0]
                cache[tag][1][int(i>=18),face]+=run_arm('frozen',camera[i,s],ds,camera[refs,s],addr[s],model,order,menu)[:,0]/6
    passed=np.zeros_like(unique)
    for key,tag in lookup.items():
        tr,path=cache[tag];passed[key]=tr>=.95 and path.min()>=.95
    counts=np.zeros_like(unique,dtype=int)
    for key,sol in selected.items():counts[key]=len(sol)
    d=dict(bank=bank,exam=exam_bank,arms=ARMS,axes='reader,arm,panel',unique=unique.tolist(),
           candidates=counts.tolist(),passed=passed.tolist(),pass_counts=passed.sum(-1).tolist(),
           observations=observations,layouts=24,distinct_exact_fits_tested=len(fits))
    (folder/'fifth.json').write_text(json.dumps(d,indent=2));print(bank,d['pass_counts'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);args=p.parse_args()
    for bank,test in [(984,980),(986,982)]:run(args.home.resolve(),bank,test)
