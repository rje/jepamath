"""Compare pair decisions during practice and transfer using saved checkpoints."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.direction_practice_score import reader,tensors,read,physical_queries
from dense_motion.playback_source_trace import match

def summarize(y,p,group,num_groups):
    correct=(p>=.5)==y
    def average(v,mask):
        bins=np.bincount(group[mask],minlength=num_groups)
        total=np.bincount(group[mask],weights=v[mask],minlength=num_groups)
        means=np.divide(total,bins,where=bins>0,out=np.full(num_groups,np.nan))
        by_layout=means.reshape(-1,3)
        n=np.isfinite(by_layout).sum(1)
        return float(np.mean(np.nansum(by_layout[n>0],1)/n[n>0]))
    all_=np.ones(len(y),bool)
    return dict(accuracy=average(correct,all_),joined_recall=average(correct,y==0),separate_recall=average(correct,y==1),
                brier=average((p-y)**2,all_),observed_pairs=len(y),empty_layout_cues=int(num_groups-len(np.unique(group))))

@torch.inference_mode()
def run(root):
    stats={}
    for s in (0,1):
        b=read(root.parent/'direction-balanced-held/bank',s);ids=b['ids'];held_index={v:i for i,v in enumerate(ids)}
        x,base=tensors(b);f,r,_=match(b)
        valid=np.isfinite(b['y'][f]) & np.isfinite(b['y'][r]);f,r=f[valid],r[valid]
        np.testing.assert_array_equal(b['y'][f],b['y'][r])
        held_groups=np.repeat([3*held_index[i]+g%3 for i,_,g,*_rest in b['rows']],b['rows'][:,5])
        np.testing.assert_array_equal(held_groups[f],held_groups[r])
        train=read(root/'train',s);xx=torch.as_tensor(train['x']);yy=train['y']
        index={v:i for i,v in enumerate(train['ids'])}
        groups=np.array([3*index[i]+g for i,g,*_ in train['key']]);size=3*len(index)
        for arm,step in [('start',0),('forward',2000),('balanced',2000),('forward',8000),('balanced',8000)]:
            p=root/'upload'/f'{s}-start.pt' if not step else root/'results'/f'{s}-{arm}-{step}.pt'
            net=reader().eval();net.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'))
            ph=(base+net(x).flatten()).sigmoid().numpy()
            hits,_=physical_queries(b,ph<.5,settings=6)
            for d,ix in enumerate((f,r)):
                xt=xx[:,d];pt=(4*torch.maximum(xt[:,0],xt[:,6])+net(xt).flatten()).sigmoid().numpy()
                k=f'{s}_{d}_{arm}_{step}'
                stats[k]=dict(train=summarize(yy,pt,groups,size),held=summarize(b['y'][ix],ph[ix],held_groups[ix],3*len(ids)),
                              complete=float(hits[:,:,3*d:3*d+3].all((3,4)).mean()))
    (root/'fit-trace.json').write_text(json.dumps(stats,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    run(p.parse_args().root)
