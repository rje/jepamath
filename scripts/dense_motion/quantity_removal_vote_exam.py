"""Evaluate terminal detectors on held rendered and photographed stock with distinct-item matching."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_real_vote_exam import evaluate
from dense_motion.quantity_real_vote_fit import VoteReader,peaks


def load(path):
    net=VoteReader().eval();net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));return net


@torch.inference_mode()
def run(data,out):
    torch.set_num_threads(1);home=out.parent
    methods=['0-aligned','0-shuffled','1-aligned','1-shuffled']
    nets=[load(out/'results'/f'{name}.pt') for name in methods]
    prior=[load(home/'quantity-real-votes/results'/f'{s}-aligned.pt') for s in (0,1)]
    with np.load(out/'rendered-test.npz') as f:
        x=torch.from_numpy(f['images']).permute(0,3,1,2).float()/255
        e=torch.from_numpy(f['empty']).permute(0,3,1,2).float()/255
        masks=f['ids']
    rendered=[]
    for net in nets+prior:
        rows=[]
        for j,(logit,mask) in enumerate(zip(net(x,e).numpy(),masks)):
            pts=peaks(logit);items=set(map(int,np.unique(mask)))-{0};k=j%11
            ids=[int(mask[y*4,x*4]) for y,x in pts];distinct=len(set(ids)-{0})
            rows.append(dict(k=k,visible=len(items),correct=sorted(ids)==list(range(1,k+1)),exact=len(pts)==k,
                             hits=distinct,points=pts))
        rendered.append(rows)
    manifest=json.loads((home/'quantity-real-stock/verified-table-files.json').read_text())
    dev=evaluate(data,[r for r in manifest if r['split']=='validation'],nets)
    report=dict(order=methods,rendered_order=methods+['prior0','prior1'],rendered=rendered,development=dev,eligible=[])
    for a,arm in enumerate(('aligned','shuffled')):
        if all(r['exact'][i]>=.8 and r['signed'][i]>=.9 and r['correct'][i]>=.8*r['n'] and r['inverse_sign'][i] is not None and r['inverse_sign'][i]>=.8 for r in dev['views'].values() for i in (a,a+2)):
            report['eligible'].append(arm)
            report.setdefault('independent',{})[arm]=evaluate(data,[r for r in manifest if r['split']=='test'],[nets[a],nets[a+2]])
    report['replicated_gain']=all(r['correct'][i]-r['correct'][i+1]>=.1*r['n'] for r in dev['views'].values() for i in (0,2))
    (out/'exam.json').write_text(json.dumps(report,separators=(',',':')))
    print('rendered complete on 80 nonempty',[sum(r['correct'] for r in rows if r['k']) for rows in rendered])
    print('eligible',report['eligible'],'replicated_gain',report['replicated_gain'])
    for v,r in dev['views'].items():print(v,{k:r[k] for k in ('exact','signed','correct','hits','miss','duplicate','background','inverse_sign','empty_errors')})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    run(a.data,a.out)
