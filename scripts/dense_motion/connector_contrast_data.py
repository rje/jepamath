"""Physically repaint all connectors independent of grouping, and trace the first visible change."""
from pathlib import Path
from itertools import product
import argparse
import json
from collections import Counter
import numpy as np
import torch
from dense_motion.temporal_connection_data import freeze_scene,networks
from dense_motion.departure_forecast_data import build_chain,queries,Reject
from dense_motion.conditional_image_data import BLUE
from dense_motion.two_groups import scene
from dense_motion.four_cap_transfer import patches
from dense_motion.pixel_path_control import spans


@torch.inference_mode()
def collect(root,c):
    folder=root/'bank';folder.mkdir(exist_ok=True,parents=True)
    nets=[networks(root.parent/'mixed-paint-lesson',s,False) for s in (0,1)]
    fields=('ids','rows','features','available','motion','pair','path','y','anchors','owner','cap_area','event_area','region_area','cap_overlap','event_overlap')
    banks=[{k:[] for k in fields} for s in (0,1)];ids=[];bad=Counter();paint=[];signals=[]
    for rank in range(16):
        for at in range(1000):
            ident=466000000+c*200000+rank*1000+at
            try:
                tray=scene(ident,c).scene.box.color[:3];lum=float(np.dot(tray,[.2126,.7152,.0722]))
                gray=.98 if lum<.5 else .02
                clips={};levels=[]
                for t in (0,1):
                    for q,col in enumerate((None,(gray,gray,gray,1.))):
                        z=build_chain(ident,c,rank,(.85,1.15)[rank%2],bool(t),4,graph='branch',paint_override=BLUE,
                                      nudge_scale=(.48,1.)[(rank//2+c)%2],cap_evidence=True,link_paint=col,link_evidence=True)
                        actions=[queries(z,w) for w in range(8)];clips[t,q]=(z,actions)
                    lo,hi=[clips[t,k][0] for k in (0,1)]
                    np.testing.assert_array_equal(lo['area'],hi['area']);np.testing.assert_array_equal(lo['without_links'],hi['without_links'])
                    np.testing.assert_array_equal([v[1] for v in clips[t,0][1]],[v[1] for v in clips[t,1][1]])
                    changes=[abs(z['movies'][:,0].astype(np.int16)-z['without_links']).max(-1) for z in (lo,hi)]
                    support=(changes[0]>0)|(changes[1]>0)
                    assert support.any((1,2)).all()
                    levels.append([[d[support].mean(),(d[support]>10).mean()] for d in changes])
                break
            except Reject as err:bad[str(err)]+=1
        else:raise RuntimeError((c,rank,bad))
        ids.append(ident);paint.append(gray);signals.append(levels)
        for b in banks:b['ids'].append(ident)
        for t in (0,1):
            if c==rank==0:
                np.savez_compressed(folder/f'example-{t}.npz',empty=clips[t,0][0]['empty'],bare=clips[t,0][0]['without_links'],original=clips[t,0][0]['movies'],contrasting=clips[t,1][0]['movies'])
            for track,img in product((0,1),repeat=2):
                z,actions=clips[t,track];image=clips[t,img][0];g=2*track+img
                for s,(det,mot,apps) in enumerate(nets):
                    b=banks[s]
                    for w,(n,pairs,m,y,known,ms,avail,feat) in enumerate(freeze_scene(z,det,mot,apps['start'],appearance=image if img!=track else None)):
                        coords,owner,events=actions[w];caps=z['cap_masks'][w]
                        anchors=np.max(np.where(ms[:,coords[:,0],coords[:,1]],np.arange(n)[:,None],-1),axis=0,initial=-1)
                        b['rows'].append([ident,t,g,w,n,len(pairs),known]);b['pair'].extend(pairs);b['motion'].extend(m);b['y'].extend(y)
                        if pairs:
                            centers=np.array([np.argwhere(mask).mean(0) for mask in ms])
                            rgb=np.array(patches(centers,pairs,image['movies'][w,0],image['empty']),dtype=np.int16)
                            b['path'].extend([spans(mask) for mask in (abs(rgb[:,:3]-rgb[:,3:]).max(1)>10)])
                            b['available'].extend(avail);b['features'].extend(feat)
                        for k,val in [('anchors',anchors),('owner',owner),('cap_area',caps.sum((1,2))),('event_area',events.sum((1,2)))]:b[k].append(val)
                        for k,val in [('region_area',ms.sum((1,2))),('cap_overlap',(ms[:,None]&caps).sum((2,3))),('event_overlap',(ms[:,None]&events).sum((2,3)))]:b[k].extend(val)
        print(c,rank,ident,sum(bad.values()),flush=True)
    for s,b in enumerate(banks):np.savez_compressed(folder/f'{c}-{s}.npz',**b)
    np.savez_compressed(folder/f'signal-{c}.npz',ids=ids,gray=paint,signal=signals)
    (folder/f'audit-{c}.json').write_text(json.dumps(dict(ids=ids,rejected=bad))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('cell',type=int);a=p.parse_args();collect(a.root,a.cell)
