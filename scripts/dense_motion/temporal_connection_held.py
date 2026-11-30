"""Independent native branch observations and filmed query outcomes for temporal evidence."""
from pathlib import Path
from itertools import product
from collections import Counter
import json
import argparse
import numpy as np
import torch
from dense_motion.temporal_connection_data import REGIMES,build_chain,freeze_scene,networks,Reject
from dense_motion.mixed_paint_lesson_data import held_memory,HELD
from dense_motion.departure_forecast_data import queries


@torch.inference_mode()
def branch_data(root,c):
    dest=root/'branches';dest.mkdir(parents=True,exist_ok=True)
    nets=[networks(root.parent/'mixed-paint-lesson',s,False) for s in (0,1)]
    fields=('ids','rows','motion','features','available','y','pair','anchors','owner','cap_area','event_area','region_area','cap_overlap','event_overlap')
    banks=[{k:[] for k in fields} for _ in nets];ids=[];bad=Counter()
    palette=np.c_[HELD[[0,2]],np.ones(2)]
    for rank in range(16):
        scale=(.85,1.15)[rank%2];strength=(.48,1.)[(rank//2+c)%2]
        ix=np.ones(4,int);ix[1]=0;ix[(0,2,3)[(rank+c)%3]]=0;coat=palette[ix if (rank+c)%2==0 else 1-ix]
        for at in range(1000):
            ident=464000000+c*200000+rank*1000+at
            try:
                clips={}
                for q,p in enumerate((None,coat)):
                    for g,(touch,nudge) in enumerate(REGIMES):
                        z=build_chain(ident,c,rank,scale,touch,4,nudge=nudge,nudge_scale=strength,graph='branch',cap_evidence=True,paint_override=p)
                        clips[q,g]=(z,[queries(z,w) for w in range(8)])
                        if g==3:np.testing.assert_array_equal(z['movies'],np.broadcast_to(z['movies'][0],z['movies'].shape))
                        if q:np.testing.assert_array_equal([a[1] for a in clips[q,g][1]],[a[1] for a in clips[0,g][1]])
                    np.testing.assert_array_equal(clips[q,0][0]['movies'][:,0],clips[q,1][0]['movies'][:,0])
                break
            except Reject as err:bad[str(err)]+=1
        else:raise RuntimeError((c,rank,bad))
        ids.append(ident)
        for b in banks:b['ids'].append(ident)
        for (q,g),(z,truth) in clips.items():
            if c==rank==0:np.savez_compressed(dest/f'example-{q}-{g}.npz',movies=z['movies'],empty=z['empty'])
            for s,(det,mot,apps) in enumerate(nets):
                b=banks[s];first=None
                for w,(n,pairs,m,y,known,ms,available,features) in enumerate(freeze_scene(z,det,mot,apps['start'])):
                    coords,owner,events=truth[w];caps=z['cap_masks'][w]
                    anchors=np.max(np.where(ms[:,coords[:,0],coords[:,1]],np.arange(n)[:,None],-1),axis=0,initial=-1)
                    if g==3:
                        observed=(np.asarray(pairs),m,available,features,anchors,ms)
                        if first is None:first=observed
                        else:
                            for i in (0,2,4,5):np.testing.assert_array_equal(observed[i],first[i])
                            for i in (1,3):np.testing.assert_allclose(observed[i],first[i],atol=2e-6,rtol=1e-6)
                            # Identical footage has one measurement. Avoid exposing roundoff
                            # from a different offset in a batched convolution to a classifier.
                            m,features=first[1],first[3]
                    b['rows'].append([ident,q,g,w,n,len(pairs),known]);b['pair'].extend(pairs);b['motion'].extend(m);b['y'].extend(y)
                    if pairs:b['available'].extend(available);b['features'].extend(features)
                    for k,v in [('anchors',anchors),('owner',owner),('cap_area',caps.sum((1,2))),('event_area',events.sum((1,2)))]:b[k].append(v)
                    for k,v in [('region_area',ms.sum((1,2))),('cap_overlap',(ms[:,None]&caps).sum((2,3))),('event_overlap',(ms[:,None]&events).sum((2,3)))]:b[k].extend(v)
        print(c,rank,ident,sum(bad.values()),flush=True)
    for s,b in enumerate(banks):np.savez_compressed(dest/f'{c}-{s}.npz',**b)
    (dest/f'audit-{c}.json').write_text(json.dumps(dict(ids=ids,rejected=bad))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('kind',choices=('branches','memory'));p.add_argument('cell',type=int);a=p.parse_args()
    if a.kind=='memory':held_memory(a.root,a.cell,panel=465)
    else:branch_data(a.root,a.cell)
