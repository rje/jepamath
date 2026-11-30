"""Store ordinary crops and measured cap support for the locked changed-region test."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.cap_support_probe import changed_masks, locations
from dense_motion.connector_coat_data import painted_owners, label_graph
from dense_motion.connector_coat_score import scores, system, bounds
from dense_motion.marked_lift import render
from dense_motion.repaint_center_data import center
from dense_motion.visible_connector_pilot import coatings, model, networks, pairs_from_masks, Reject, seeded_masks, settings, window


@torch.inference_mode()
def collect(root, c):
    home = root.parent
    cuts = json.loads((home/'center-readout-481/thresholds.json').read_text())
    nets = []
    for s in (0, 1):
        det = networks(home/'mixed-paint-lesson', s, False)[0]
        mark = model().eval()
        mark.load_state_dict(torch.load(home/'repaint-centers/results'/f'{s}-varied-2000.pt', weights_only=True, map_location='cpu'))
        nets.append((det, mark, cuts[str(s)]['centroid']['threshold']))
    for rank in range(16):
        n = 3+(rank//4+c)%2
        paint = settings(c+101, rank, n, True)
        for attempt in range(1000):
            ident = 487000000+c*200000+rank*1000+attempt
            coats = coatings(ident,c,rank,True)
            try:
                films = [render(ident,c,rank,n,paint,coat) for coat in coats]
                break
            except Reject:
                pass
        else:
            raise RuntimeError((c,rank))
        own = np.array([painted_owners(z,ident,c,rank,paint,coat) for z,coat in zip(films,coats)])
        bank = {}
        for q,z in enumerate(films):
            frames = z['movies'].reshape(-1,128,128,3)
            obs = torch.from_numpy(frames)
            keep = window(z)
            rev = dict(z,movies=z['movies'][:,::-1].copy(),departures=z['end_departures'],cap_masks=z['track_masks'][:,-1])
            for s,(det,mark,cut) in enumerate(nets):
                heat = mark(obs)[:,0].sigmoid().numpy()
                masks = [[seeded_masks(f,z['empty'],keep,l,h,'centroid',cut) for f,l,h in zip(frames,det(obs).numpy(),heat)],
                         [changed_masks(f,z['empty'],keep,locations(h,keep,'centroid',cut)) for f,h in zip(frames,heat)]]
                for arm,ms in enumerate(masks):
                    ix = np.arange(len(ms)).reshape(-1,5)[:,::-1].ravel()
                    for d,(view,seq) in enumerate(((z,ms),(rev,[ms[i] for i in ix]))):
                        for w,(k,pairs,_,rgb,y,_,mask) in enumerate(pairs_from_masks(view,seq,return_masks=True)):
                            cap = view['cap_masks'][w]
                            ys,xs = np.array([center(m) for m in cap]).T
                            anchor = np.max(np.where(mask[:,ys,xs],np.arange(k)[:,None],-1),axis=0,initial=-1)
                            truth = own[q,d,w].copy()
                            if (own[:,:,w] != truth).any() or len(set(truth)) != len(view['departures'][w]):
                                truth[:] = -1
                            row = dict(pair=np.asarray(pairs,int).reshape(-1,2),rgb=np.array(rgb,np.uint8).reshape(-1,6,16,24),
                                       y=y,anchor=anchor,ov=(mask[:,None]&cap).sum((2,3)),area=cap.sum((1,2)),truth=truth)
                            bank.update({f'{s}_{q}_{arm}_{d}_{w}_{k}':v for k,v in row.items()})
        np.savez_compressed(root/f'{ident}.npz',**bank)
        print(c,rank,ident,flush=True)


def evaluate(root,s):
    files = sorted(root.glob('487*.npz'));assert len(files)==64
    nets = {a:system(root,s,a) for a in ('start','tray','varied')}
    hist = {}
    for file in files:
        with np.load(file) as z:
            for q,arm in np.ndindex(2,2):
                pre = f'{s}_{q}_{arm}_'
                keys = sorted(k[:-4] for k in z.files if k.startswith(pre) and k.endswith('_rgb'))
                rows = [{k:z[key+'_'+k] for k in ('rgb','pair','y','anchor','ov','area','truth')} for key in keys]
                assert len(rows) in (8,16)
                raw = np.concatenate([r['rgb'] for r in rows])
                preds = {k:scores(net,raw,'full')<.5 if len(raw) else np.zeros(0,bool) for k,net in nets.items()}
                preds['removal'] = np.concatenate([r['y']==0 for r in rows])
                for a,pred in preds.items():
                    hit = [];offset = 0
                    for r in rows:
                        end = offset+len(r['rgb']);hit.append(label_graph(len(r['ov']),r['pair'],pred[offset:end],r['anchor'],r['ov'],r['area'],r['truth']));offset=end
                    hist.setdefault(f'{q}_{arm}_{a}',[]).append(float(all(hit)))
    boot = np.random.default_rng(487502).integers(64,size=(10000,64))
    scores_by = {k:bounds(np.array(v),boot) for k,v in hist.items()}
    effects = {}
    for q in (0,1):
        var = np.array(hist[f'{q}_1_varied'])
        effects[f'practice_{q}'] = bounds(var-np.array(hist[f'{q}_1_tray']),boot)
        effects[f'regions_{q}'] = bounds(var-np.array(hist[f'{q}_0_varied']),boot)
    ok = scores_by['1_1_varied'][0]>=.75 and effects['practice_1'][0]>=.10 and effects['practice_1'][1]>0 and effects['practice_0'][0]>=-.05
    ref = json.loads((root.parent/'cap-support-487/final.json').read_text())['systems']
    for q,arm in np.ndindex(2,2):
        assert scores_by[f'{q}_{arm}_removal'][0]==ref[f'{s}_{q}_{arm}'][2]
    out=dict(systems=scores_by,effects=effects,complete_gate=bool(ok),region_benefit=bool(effects['regions_1'][1]>0))
    (root/f'final-{s}.json').write_text(json.dumps(out,indent=2)+'\n')
    np.savez_compressed(root/f'layouts-{s}.npz',**hist)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--cell',type=int);g.add_argument('--seed',type=int)
    a=p.parse_args()
    collect(a.root,a.cell) if a.cell is not None else evaluate(a.root,a.seed)
