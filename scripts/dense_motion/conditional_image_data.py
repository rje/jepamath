"""Collect crowded appearance/motion evidence with independent training and matched paint tests."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.four_cap_transfer import load, observed_pairs, Reject
from dense_motion.rigid_reference_data import pack as pack_assemblies
from dense_motion.third_group_data import build


PANELS={'train':445,'crowd':446,'assemblies':447}
BLUE=(.36,.57,.93,1.)


@torch.inference_mode()
def collect(root,cell,split):
    panel=PANELS[split];folder=root/split
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'held').mkdir(exist_ok=True)
    if split=='assemblies':
        return pack_assemblies(folder,cell,panel=panel,home=root.parent)
    detectors=[load(root.parent/'near-pair-fit',s,'near') for s in (0,1)]
    paints={'held':None}
    if split=='crowd':paints['blue']=BLUE
    groups={(tag,s):{k:[] for k in ('ids','rows','pair','x','patch','y')} for tag in paints for s in (0,1)}
    rejected=Counter()
    for rank in range(24 if split=='train' else 16):
        signs=np.array([1,-1,(-1)**(rank//2)])*(-1)**(rank+cell)
        for attempt in range(1800):
            ident=panel*1000000+cell*200000+rank*1000+(attempt//1000)*65000+attempt%1000
            try:
                scenes={(tag,mode):build(ident,cell,rank,direction=sign,balanced=True,departures=True,paint_override=paint)
                        for tag,paint in paints.items() for mode,sign in enumerate((1,-1,signs))}
                break
            except Reject as err:
                rejected[str(err)]+=1
        else:
            raise RuntimeError((cell,rank,rejected))
        for bank in groups.values():bank['ids'].append(ident)
        for (tag,mode),scene in scenes.items():
            for n in (2,3):
                movies=scene[f'movies{n}'];departures=scene[f'departures{n}']
                np.testing.assert_array_equal(movies[:,0],scenes[tag,0][f'movies{n}'][:,0])
                np.testing.assert_array_equal(departures,scenes[tag,0][f'departures{n}'])
                # Both paints use the same mesh, orientation, and displacement; their
                # rasterized material centroids may differ at a boundary pixel.
                if tag=='blue':
                    assert np.max(np.abs(scene[f'physical{n}']-scenes['held',mode][f'physical{n}']))<=1.
                if cell==rank==0 and n==3:
                    np.savez_compressed(folder/f'example-{tag}-{mode}.npz',movies=movies,empty=scene['empty'])
                native=dict(scene,movies=movies,departures=departures)
                for s,detector in enumerate(detectors):
                    b=groups[tag,s]
                    for w,(count,pairs,x,patch,y,known) in enumerate(observed_pairs(native,detector)):
                        b['rows'].append([ident,mode,n,w,count,len(pairs),known]);b['pair'].extend(pairs)
                        b['x'].extend(x);b['patch'].extend(patch);b['y'].extend(y)
        print(cell,rank,ident,sum(rejected.values()),flush=True)
    for (tag,s),bank in groups.items():
        (folder/tag).mkdir(exist_ok=True)
        np.savez_compressed(folder/tag/f'{cell}-{s}.npz',**bank)
    (folder/f'cell-{cell}.json').write_text(json.dumps(dict(ids=bank['ids'],rejected=rejected))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('split',choices=PANELS);p.add_argument('cell',type=int)
    a=p.parse_args();collect(a.root,a.cell,a.split)
