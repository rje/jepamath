"""Measure whether ordinary stock correspondence rewards more than sharing a quantity."""
import argparse,json
from pathlib import Path
import numpy as np
from dense_motion.quantity_match_score import embeddings
from dense_motion.quantity_choices import STOCKS


def run(panel,weights):
    ids,h=embeddings(panel,weights);cts=[]
    for ident in ids:
        with np.load(panel/'groups'/f'{ident}.npz') as z:cts.append(z['sizes'])
    ct=np.stack(cts);rows={}
    for same in (True,False):
        correct=[];tally=[]
        for i,j in zip(*np.triu_indices(8,1),strict=True):
            if (STOCKS[i]==STOCKS[j])!=same:continue
            for a,b in ((i,j),(j,i)):
                q=h[:,a,0]
                d=(q*h[:,a,1]).sum(-1)-(q*h[:,b,1]).sum(-1)
                diff=abs(ct[:,a,:,0]-ct[:,b,:,1])-abs(ct[:,a,:,0]-ct[:,a,:,1])
                correct.append((d>0)+.5*(d==0));tally.append((diff>0)+.5*(diff==0))
        rows['equal' if same else 'different']=dict(queries_per_layout=len(correct),models=np.stack(correct).mean((0,1)).tolist(),tally=np.stack(tally).mean((0,1)).tolist())
    (panel/'stock-identity.json').write_text(json.dumps(dict(layouts=len(ids),groups=rows),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel',type=Path);p.add_argument('weights',type=Path)
    a=p.parse_args();run(a.panel,a.weights)
