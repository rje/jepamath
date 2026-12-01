"""Choose vote thresholds solely from the number of witnessed training arrivals."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import label,maximum_filter
from dense_motion.quantity_real_insert_source import read
from dense_motion.quantity_real_vote_exam import evaluate,VoteReader


def threshold(scores,stocks):
    # As the threshold crosses a group of equal scores, each such peak casts one more vote.
    ids=np.concatenate([np.full(len(s),i) for i,s in enumerate(scores)])
    values=np.concatenate(scores)
    order=np.argsort(-values,kind='stable');ids=ids[order];values=values[order]
    cut=np.r_[0,np.flatnonzero(values[:-1]!=values[1:])+1,len(values)]
    stock=np.array(stocks);counts=np.zeros_like(stock)
    error=best=int(stock.sum());opt=float(np.nextafter(values[0],np.float32(np.inf)))
    for start,stop in zip(cut[:-1],cut[1:]):
        images,extra=np.unique(ids[start:stop],return_counts=True)
        was=counts[images]-stock[images];error+=int((abs(was+extra)-abs(was)).sum())
        counts[images]+=extra
        if error<best:opt,best=float(values[start]),error
    return dict(threshold=opt,sum_absolute_error=best,frames=len(stocks))


def heights(scores):
    maxima=scores==maximum_filter(scores,size=3,mode='constant',cval=-np.inf)
    regions,n=label(maxima,np.ones((3,3)))
    _,positions=np.unique(regions,return_index=True)
    return scores.ravel()[positions[1:]] if not maxima.all() else scores.ravel()[:1]


class Calibrated(torch.nn.Module):
    def __init__(self,net,threshold):
        super().__init__();self.net=net;self.threshold=threshold
    def forward(self,images,empty):
        return self.net(images,empty)-self.threshold


@torch.inference_mode()
def run(data,out):
    torch.set_num_threads(1)
    train=json.loads((out.parent/'quantity-local-real-stock/source.json').read_text())
    manifest=json.loads((out.parent/'quantity-real-stock/verified-table-files.json').read_text())
    nets=[];locked=[]
    for seed in (0,1):
        for arm in ('aligned','displaced'):
            net=VoteReader().eval();net.load_state_dict(torch.load(out/'results'/f'{seed}-{arm}.pt',map_location='cpu',weights_only=True))
            scores=[];stocks=[]
            for rec in train:
                x=torch.from_numpy(np.stack([read(data/p) for p in rec['frames']])).permute(0,3,1,2).float()/255
                scores.extend(heights(m) for m in net(x,x[:1].expand_as(x)).numpy())
                stocks.extend(range(len(x)))
            setting=threshold(scores,stocks);locked.append(dict(seed=seed,arm=arm,**setting))
            nets.append(Calibrated(net,setting['threshold']))
    (out/'threshold-lock.json').write_text(json.dumps(locked,indent=2))
    dev=evaluate(data,[r for r in manifest if r['split']=='validation'],nets)
    report=dict(lock=locked,development=dev,eligible=[])
    for a,name in enumerate(('aligned','displaced')):
        if all(r['exact'][i]>=.8 and r['signed'][i]>=.9 and r['correct'][i]>=.8*r['n'] and r['inverse_sign'][i] is not None and r['inverse_sign'][i]>=.8 for r in dev['views'].values() for i in (a,a+2)):
            report['eligible'].append(name)
            report.setdefault('independent',{})[name]=evaluate(data,[r for r in manifest if r['split']=='test'],[nets[a],nets[a+2]])
    (out/'calibration.json').write_text(json.dumps(report,separators=(',',':')))
    print(locked)
    for v,r in dev['views'].items():print(v,{k:r[k] for k in ('exact','correct','signed','inverse_sign','empty_errors','hits','duplicate','background')})
    print('eligible',report['eligible'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    run(a.data,a.out)
