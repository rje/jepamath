"""Check all previously tested membership and length conditions using frozen historical proposals."""
import argparse
from itertools import product
import json
from pathlib import Path
import numpy as np
import torch

from dense_motion.painted_appearance_score import networks
from dense_motion.conditional_image_score import physical_queries
from dense_motion.five_cap_transfer import counts
from dense_motion.chain_length_score import batch_scores, patch_scores, draws, describe, read


@torch.inference_mode()
def evaluate(root):
    stats={};delta={};passed={};rd=draws(4,16,456993);layouts={}
    for s in (0,1):
        _,mot,apps=networks(root,s,True)
        _,_,base=networks(root,s,False)
        for family,folder in [('query','departure-forecast'),('length','five-cap-transfer')]:
            b=read(root.parent/folder/'held',s)
            m=batch_scores(mot,b['x'])<.5
            for arm,app in {**base,**apps}.items():
                if arm.endswith('2000'):continue
                votes=m&(patch_scores(app,b['patch'],'full')<.5)
                if family=='query':
                    exact,_=physical_queries(b,votes)
                    data={(q,g):exact[:,q,g].all((1,2)) for q,g in product((0,1),range(5))}
                else:
                    data={}
                    for (q,t,n),p in counts(b,votes).items():
                        truth=1+np.array([w.bit_count() for w in range(p.shape[1])])
                        data[q,t,n]=(p==truth).all(1)
                for key,hit in data.items():
                    k='_'.join(map(str,(s,family,*key)))
                    if arm=='start':
                        prior=np.load(root.parent/'conditional-image/final-layouts.npz')
                        old=prior[f'{k}_fixed']
                        expected=old.all((1,2)) if family=='query' else (old==1+np.array([w.bit_count() for w in range(old.shape[1])])).all(1)
                        np.testing.assert_array_equal(hit,expected)
                    layouts[k+'_'+arm]=hit
                    stats[k+'_'+arm]=describe(hit,rd)
                    if arm!='start':
                        v=describe(hit.astype(float)-layouts[k+'_start'],rd)
                        delta[k+'_'+arm]=v;passed[k+'_'+arm]=bool(v[0]>=-.05)
    np.savez_compressed(root/'retention-layouts.npz',**layouts)
    (root/'retention.json').write_text(json.dumps(dict(systems=stats,effects=delta,gates=passed),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();evaluate(a.root)
