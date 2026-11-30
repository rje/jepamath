"""Describe learned pair discrimination and false joins on each side of passive transfer."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from scipy.stats import rankdata
from dense_motion.passive_contact_fit import PassiveReader,ARMS
from dense_motion.localized_probes import read


def summary(score,target):
    target=target.astype(bool);hits=score>0;nr=target.sum();ns=(~target).sum();ranks=rankdata(score)
    return dict(total=len(score),positive=int(nr),accuracy=float((hits==target).mean()),
        sensitivity=float(hits[target].mean()),specificity=float((~hits[~target]).mean()),
        auc=float((ranks[target].sum()-nr*(nr+1)/2)/(nr*ns)))


@torch.inference_mode()
def examine(root,weights):
    train=root.parent/'contact-passive-509';out={}
    for s in (0,1):
        with np.load(train/'upload'/f'{s}.npz') as z:x=torch.from_numpy(z['x']);y=z['y']
        data={};features={}
        for p in sorted(root.glob('510*.pkl.gz')):
            for (seed,q,t,d,w),r in read(p)['rows'].items():
                if seed!=s:continue
                take=r['known']
                features.setdefault(q,[]).append(r['x'][take]);data.setdefault(q,[]).append(~r['target'][take])
        bank={q:torch.from_numpy(np.concatenate(items)) for q,items in features.items()}
        for j,arm in enumerate(ARMS):
            model=PassiveReader(x.shape[1])
            model.load_state_dict(torch.load(weights/f'{s}-{arm}-8000.pt',map_location='cpu',weights_only=True));model.eval()
            scores=torch.cat([model(part) for part in x.split(512)]).numpy()
            metrics=dict(training_own_targets=summary(scores,y[:,j]),training_contact_targets=summary(scores,y[:,0]))
            for q,b in bank.items():
                values=torch.cat([model(part) for part in b.split(512)]).numpy()
                metrics[f'held_{q}']=summary(values,np.concatenate(data[q]))
            out[f'{s}_{arm}']=metrics
    (root/'pair-quality.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('weights',type=Path)
    a=p.parse_args();examine(a.root,a.weights)
