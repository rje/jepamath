"""Freeze disjoint panels, separate the fit features, and package only evaluation movies."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(root,previous):
    upload=root/'upload';upload.mkdir(exist_ok=True)
    manifest=read(root/'manifest.json')
    spectra={};dev=[]
    for split,quota,namespace in [('train',32,1809000000),('development',16,1810000000)]:
        panel=[row for row in manifest if row['file'].startswith(split+'/')]
        assert len(panel)==quota*4 and len({row['seed'] for row in panel})==quota*4
        for cell in range(4):
            sub=[row for row in panel if row['cell']==cell]
            assert len(sub)==quota and sum(row['orientation'] for row in sub)==quota//2
            assert all(namespace+cell*10000<=row['seed']<namespace+cell*10000+quota*30 for row in sub)
        features=[]
        for row in panel:
            path=root/row['file']
            assert digest(path)==row['sha256']
            with np.load(path) as data:
                f={k:data[k] for k in ('x','initial','target','banks')};f.update(seed=row['seed'],cell=row['cell'])
                features.append(f)
                if split=='development':
                    name=f"movie-{row['seed']}.npz"
                    np.savez_compressed(upload/name,**{k:data[k] for k in ('queries','alternatives','box','hopper','ring')})
                    dev.append(dict(seed=row['seed'],file=name,sha256=digest(upload/name)))
        destination=upload/'train.npz' if split=='train' else root/'evaluation.npz'
        np.savez_compressed(destination,**{k:np.stack([r[k] for r in features]) for k in features[0]})
        spectra[split]=dict(layouts=len(panel),sha256=digest(destination),first=panel[0]['seed'],last=panel[-1]['seed'])
    old=read(previous/'heldout/manifest.json')['rows'][0]
    check=upload/'historical-check.npz';shutil.copyfile(previous/'test'/old['file'],check)
    assert digest(check)==old['sha256']
    replay={}
    for i in (0,1):
        parent=f'plain{i}';folder=previous/'results';a=read(folder/f'{parent}-000.json')['rows'][0]
        b=read(folder/'comparators'/f'{parent}-000.json')['rows'][0]
        assert a['seed']==b['seed']==old['seed']
        replay[parent]=dict(whole=a['true']['late'],sum=b['scores']['sum'])
    (upload/'panel.json').write_text(json.dumps(dict(check=dict(file=check.name,sha256=digest(check)),
                              development=dev,replay=replay),indent=2)+'\n')
    (root/'preflight.json').write_text(json.dumps(dict(qualified=True,source_manifest=digest(root/'manifest.json'),panels=spectra),indent=2)+'\n')
    print(spectra,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('old',type=Path)
    a=p.parse_args();package(a.root,a.old)
