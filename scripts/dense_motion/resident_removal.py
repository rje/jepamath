"""Combine visually estimated resident stock with a frozen local extraction forecast."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from dense_motion.one_removal_pack import track
from dense_motion.one_removal_fit import model,frames,reverse
from dense_motion.striped_rigid import build,Reject,window,load,partition,hidden,FrozenModels,draws,describe


@torch.inference_mode()
def cache(root,c):
    home=root.parent
    head=FrozenModels(home);ws=np.load(home/'stock-invariance/results/directions.npz')
    nets=[load(home/'near-pair-fit',s,'near') for s in (0,1)]
    predictors={}
    for s in (0,1):
        for a in ('history','static','permuted'):
            p=model();p.load_state_dict(torch.load(home/'one-removal/results'/f'{s}-{a}.pt',map_location='cpu',weights_only=True))
            predictors[s,a]=p.eval()
    rows=[];reject=Counter();data={}
    for rank in range(16):
        n=(rank//4+c)%4
        for at in range(3000):
            sid=401000000+c*200000+(at//1000)*60000+rank*1000+at%1000
            try:z=build(sid,c,rank,intervention=True,removal=True,residents=n);break
            except Reject as e:reject[str(e)]+=1
        else:raise RuntimeError((c,rank,reject))
        rows.append(dict(sid=sid,n=n));data.setdefault('residents',[]).append(n)
        if rank==0:np.savez_compressed(root/f'example-{c}.npz',**z)
        ims=z['intervention'].reshape(10,128,128,3)
        ch=abs(ims.astype(np.int16)-z['closed']).max(-1)>10
        masks=z.get('resident_masks',np.empty((0,128,128),bool))
        for s,net in enumerate(nets):
            regs=[partition(p,window(z))[0] for p in net(torch.from_numpy(ims)).numpy()]
            poses=[];stat=[]
            for reg,change in zip(regs,ch,strict=True):
                active=(reg&change).sum((1,2))>=.5*reg.sum((1,2))
                stat.append(reg[~active]);poses.append([np.argwhere(m).mean(0) for m in reg[active]])
            tracks=[]
            for j in (0,5):
                seq=poses[j:j+5];tracks.append(track(seq+seq[-2::-1]))
            x=torch.tensor(np.array(tracks),dtype=torch.float32)
            data.setdefault(f'{s}_visible_tracks',[]).append(x.numpy()[:,:,4].all(1))
            def quantity(images,regions):
                v=hidden(images,z,s,head,regions=regions)
                return np.stack([u.sum(0) for u in v])@ws[f'resize{s}']
            res=quantity(ims[::5],stat[::5])
            actual=quantity(ims[::5],[masks,masks])
            full=quantity(ims[::5],regs[::5])
            future=hidden(z['future_after_one'],z,s,head,net)
            outputs=dict(residents=res, verified_residents=actual, final_minus_one=full-1,
                         future=np.stack([h.sum(0) for h in future])@ws[f'resize{s}'])
            for arm in ('history','static','permuted'):
                v=frames(x,arm);p=predictors[s,arm]
                pred=((p(v)+p(reverse(v)))*.5).numpy().ravel()
                outputs[arm]=res+pred
                if arm=='history':
                    outputs['true_residents']=n+pred
                    outputs['verified']=actual+pred
            for k,v in outputs.items():data.setdefault(f'{s}_{k}',[]).append(v)
    np.savez_compressed(root/f'out-{c}.npz',**data)
    (root/f'manifest-{c}.json').write_text(json.dumps(dict(rows=rows,rejected=dict(reject)))+'\n')


def summary(root):
    data={}
    for c in range(4):
        with np.load(root/f'out-{c}.npz') as z:
            for k,v in z.items():data.setdefault(k,[]).extend(v)
    n=np.array(data.pop('residents'));assert np.all(np.bincount(n)==16)
    y=n[:,None]+[0,1];d={};gates={}
    rd=draws(4,16,401003)
    for s in (0,1):
        hits={}
        for k in ('residents','verified_residents','final_minus_one','future','history','static','permuted','true_residents','verified'):
            v=np.array(data[f'{s}_{k}'])
            target=n[:,None] if k in ('residents','verified_residents') else y
            hits[k]=hit=(abs(v-target)<.5).all(1)
            delta=v[:,1]-v[:,0]
            d[f'{s}_{k}']=dict(joint=describe(hit,rd),contrast=describe(abs(delta-1)<.5,rd),mean_delta=describe(delta,rd),by_n=[float(hit[n==i].mean()) for i in range(4)])
        d[f'{s}_coverage']=describe(np.array(data[f'{s}_visible_tracks']).all(1),rd)
        v=d[f'{s}_history'];gain=v['vs_static']=describe(hits['history'].astype(float)-hits['static'],rd)
        gates[str(s)]=bool(v['joint'][0]>=.85 and v['contrast'][0]>=.85 and min(v['by_n'])>=.75 and gain[0]>=.25 and gain[1]>0)
    (root/'summary.json').write_text(json.dumps(dict(systems=d,gates=gates,qualify=all(gates.values())),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int)
    a=p.parse_args()
    if a.cell is None:summary(a.root)
    else:cache(a.root,a.cell)
