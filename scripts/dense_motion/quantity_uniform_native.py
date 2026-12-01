"""Score both original frozen predictors on the identical fresh visual ending galleries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(path.read_text())


def main(data,out,kind):
    manifest=read(data/'queries'/'panel.json')
    weights=data/('models' if kind=='whole' else 'historical')
    spec=read(weights/'models.json')
    for seed in (0,1):
        parent=f'plain{seed}'
        if kind=='whole':
            from signed_visual.forecast import network_files
            from sequence_learning.evaluate import load_heads
            from sequence_learning.score import score_layout
            nets=network_files(weights,data/'reference',spec,parent)
            heads={'true':load_heads(weights,spec,parent,'cuda')['true']}
            def runner(z):
                return score_layout(z,nets,heads)['true']
        else:
            from two_trip_confirmation.run import networks
            from two_trip_confirmation.scoring import raw_score
            params=networks(weights,spec,parent,data/'reference')
            def runner(z):
                return {'sum':raw_score(z,*params,eventwise=True)['scores']['sum']}
        records=[]
        rows=[manifest['check'],*manifest['development']]
        for i,row in enumerate(rows):
            p=data/'queries'/row['file']
            if hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:
                raise ValueError('Development movie identity mismatch')
            with np.load(p) as z:
                shared={k:z[k] for k in ('hopper','ring','alternatives','box')}
                raw=z['queries']
                if i==0:
                    check=runner(dict(queries=raw,**shared))
                    key='late' if kind=='whole' else 'sum'
                    previous=manifest['replay'][parent][kind]
                    error=float(np.max(np.abs(np.asarray(check[key])-previous)))
                    print('archived replay',kind,parent,error,flush=True)
                    # Float kernels can differ slightly between GPU generations.
                    if error>1e-3:raise ValueError('Historical scoring replay diverged')
                    continue
                assert raw.shape==(3,4,56,128,128,3)
                values=[runner(dict(queries=movie,**shared)) for movie in raw]
            records.append(dict(seed=row['seed'],sizes=values))
            if (i%8)==0:
                path=out/f'{kind}{seed}-{i:03d}.json';tmp=path.with_suffix('.tmp')
                tmp.write_text(json.dumps(records)+'\n');os.replace(tmp,path);records=[]
                print('operator_step',18000+(0 if kind=='whole' else 128)+64*seed+i,flush=True)
        assert not records


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path);p.add_argument('kind',choices=['whole','sum'])
    a=p.parse_args();main(a.data,a.out,a.kind)
