"""Score trained and initialized group comparators on the frozen area-controlled choices."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_match_fit import ARMS, pack
from set_comparison.network import Comparator


@torch.inference_mode()
def embeddings(folder, weights):
    ids,x,mask=pack(folder)
    emb=[]
    torch.set_num_threads(1)
    for seed in (0,1):
        methods=[]
        for arm in ARMS:
            net=Comparator('sum')
            net.load_state_dict(torch.load(weights/f'{seed}-{arm}.pt',map_location='cpu',weights_only=True));net.eval()
            h=net(torch.from_numpy(x[:,:,seed]).float(),torch.from_numpy(mask[:,:,seed]))
            methods.append(h.numpy())
        emb.append(np.stack(methods,axis=3))
    return ids,np.stack(emb,axis=3)


def run(folder,weights):
    with np.load(folder/'choices.npz') as z:trials,query_ids=z['trials'],z['ids']
    ids,h=embeddings(folder,weights)
    np.testing.assert_array_equal(ids,query_ids)
    block,i,k,j,a,l,b,n,m,f=trials.T
    # The indices in each choice specify the physically matched candidate first.
    q=h[i,k,0];correct=h[j,a,1];wrong=h[l,b,1]
    margin=np.sum(q*correct,axis=-1)-np.sum(q*wrong,axis=-1)
    scores=(margin>0).astype(float)+.5*(margin==0)
    blocks=np.unique(block);cells=np.array([ids[i[block==v][0]]//10000 for v in blocks])
    rng=np.random.default_rng(680)
    draws=np.concatenate([rng.choice(np.flatnonzero(cells==c),(5000,np.sum(cells==c))) for c in np.unique(cells)],axis=1)
    def stats(selected):
        sums=np.zeros((len(blocks),4,2,len(ARMS)));counts=np.zeros((len(blocks),4))
        for z,v in enumerate(blocks):
            for y in range(4):
                ok=(block==v)&(n==y+2)&selected;qs=8*i[ok]+k[ok];data=scores[ok]
                for key in np.unique(qs):
                    sums[z,y]+=data[qs==key].mean(0);counts[z,y]+=1
        sample=sums[draws].sum(1)/counts[draws].sum(1)[...,None,None]
        avg=sums.sum(0)/counts.sum(0)[...,None,None]
        return avg, sample
    avg,boot=stats(np.ones(len(f),bool));mis,_=stats(f==0);fav,_=stats(f==1)
    gain=avg[...,2,None]-avg[...,:2];delta=boot[...,2,None]-boot[...,:2]
    ci=np.quantile(delta.mean(1),[.025,.975],axis=0)
    checks=dict(absolute=bool((avg[...,2]>=.8).all()),against_area=bool((mis[...,2]>=.75).all()),
                gain=bool((gain.mean(0)>=.05).all()),paired_interval=bool((ci[0]>0).all()))
    result=dict(arms=ARMS,layouts=len(ids),blocks=len(blocks),trials=len(trials),scores=avg.tolist(),interval=np.quantile(boot,[.025,.975],axis=0).tolist(),
                area_misleading=mis.tolist(),area_favorable=fav.tolist(),mean_gain=gain.mean(0).tolist(),gain_interval=ci.tolist(),
                checks=checks,qualified=all(checks.values()))
    np.savez_compressed(folder/'model-choices.npz',margin=margin,trials=trials,ids=ids)
    (folder/'model-results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('weights',type=Path)
    a=p.parse_args();run(a.folder,a.weights)
