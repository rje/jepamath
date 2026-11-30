"""Trace grouping errors by intervening on the votes before component counting."""
import argparse
import json
from pathlib import Path
from itertools import product
import numpy as np
import torch
from dense_motion.branching_score import grouped,read,patch_scores,batch_scores,model,BindingModel,draws,describe
from dense_motion.turn_nudge_score import TRUTH


def trace(root,arm):
    source=root.parent/'turn-nudge'
    folder,weight_file,expected=('start','mixed','baseline') if arm=='start' else ('results','both','final')
    rd=draws(4,16,440913)
    out={};audit={};records={}
    prior=np.load(source/f'{expected}-layouts.npz')
    for s in (0,1):
        weights=torch.load(source/folder/f'{s}-{weight_file}.pt',map_location='cpu',weights_only=True)
        mot=BindingModel('raw').eval();app=model().eval()
        mot.load_state_dict(weights['motion']);app.load_state_dict(weights['appearance'])
        for kind in ('graphs','expansion'):
            b=read(source/kind,s);exp=kind=='expansion'
            m=batch_scores(mot,b['x'])<.5;a=patch_scores(app,b['patch'],'full')<.5
            joined=b['y']==0;apart=b['y']==1;readable=joined|apart
            votes={'original':m&a,'motion_veto':(m|joined)&a,'appearance_veto':m&(a|joined),
                   'both_vetoes':(m&a)|joined,'false_join':(m&a)&~apart,
                   'all':((m&a)|joined)&~apart}
            data={name:grouped(b,v,440,partial=exp) for name,v in votes.items()}
            records[f'{kind}_ids']=b['ids']
            fields=np.repeat(b['rows'][:,:5],b['rows'][:,6],axis=0)
            assert len(fields)==len(b['y'])
            for q,t,g in product((0,1),((1,) if exp else (0,1)),range(3)):
                key=f'{s}_{kind}_{q}_{t}_{g}';sl=slice(1,None) if exp else slice(None)
                pred=data['original'][:,q,t,g]
                np.testing.assert_array_equal(pred,prior[key+'_'+arm])
                actual=(pred[:,sl]==TRUTH[sl]).all(1)
                cell=(fields[:,1]==q)&(fields[:,2]==t)&(fields[:,3]==g)
                if exp:cell&=fields[:,4]>0
                audit[key]=dict(pairs=int(cell.sum()),unreadable=int((cell&~readable).sum()),
                    true_links=int((cell&joined).sum()),separate=int((cell&apart).sum()),
                    motion_veto=int((cell&joined&~m).sum()),appearance_veto=int((cell&joined&~a).sum()),
                    rejected_by_both=int((cell&joined&~a&~m).sum()),false_join=int((cell&apart&m&a).sum()))
                for name,z in data.items():
                    p=records[key+'_'+name]=z[:,q,t,g].copy()
                    hit=(p[:,sl]==TRUTH[sl]);joint=hit.all(1)
                    out[key+'_'+name]=dict(joint=describe(joint,rd),direct=describe(hit.mean(1),rd),
                        gain=describe(joint.astype(float)-actual,rd),recovered=int((joint&~actual).sum()),
                        newly_wrong=int((~joint&actual).sum()))
    np.savez_compressed(root/f'{arm}-layouts.npz',**records)
    (root/f'{arm}.json').write_text(json.dumps(dict(systems=out,audit=audit),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('arm',choices=['start','both'])
    args=p.parse_args();trace(args.root,args.arm)
