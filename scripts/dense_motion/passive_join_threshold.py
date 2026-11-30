"""Calibrate a single decision threshold per seed on ordinary-video predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.passive_contact_score import load_reader
from dense_motion.localized_probes import read
from dense_motion.connector_coat_data import label_graph
from dense_motion.two_weak_probes import components

GRID=np.arange(-2,2.01,.5)


@torch.inference_mode()
def collect(root,panel):
    home=root.parent
    nets=[load_reader(home/'passive-scale-513/results'/f'{s}-288-8000.pt') for s in (0,1)]
    source=home/f'contact-passive-{panel}'
    dest=root/f'{panel}.npz'
    stats=[];ids=[];known=[]
    for file in sorted(source.glob(f'{panel}*.pkl.gz')):
        ids.append(int(file.name.split('.')[0]))
        ok=np.ones((2,2,len(GRID)),bool);verified=True
        rows=read(file)['rows']
        for (s,q,t,d,w),r in rows.items():
            truth=r['tr']
            ver=(truth>=0).all() and np.array_equal(truth,rows[s,1-q,t,d,w]['tr'])
            verified &= ver
            if not ver:
                ok[s,q]=False
                continue
            x=nets[s](torch.from_numpy(r['x'])).numpy()
            for i in np.flatnonzero(ok[s,q]):
                joins=x>GRID[i]
                ok[s,q,i]=components(r['n'],r['pair'][joins])[0]==len(set(truth)) and label_graph(r['n'],r['pair'],joins,r['anchor'],r['ov'],r['area'],truth)
        stats.append(ok);known.append(bool(verified))
    for file in sorted(source.glob(f'{panel}*.rejected')):
        ids.append(int(file.stem));known.append(False);stats.append(np.zeros((2,2,len(GRID)),bool))
    assert len(set(ids))==len(ids)==64
    np.savez_compressed(dest,ids=ids,ok=stats,verified=known)
    return np.stack(stats),known


def run(root,panel):
    root.mkdir(exist_ok=True)
    lock=root/'thresholds.json'
    if panel==514:
        selected=json.loads(lock.read_text())['indices']
    obs,known=collect(root,panel);counts=obs.sum(0);default=int(np.flatnonzero(GRID==0)[0])
    if panel==510:
        selected=[max(range(len(GRID)),key=lambda i:(counts[s,:,i].min(),counts[s,:,i].sum(),-abs(GRID[i]),-GRID[i])) for s in (0,1)]
        lock.write_text(json.dumps(dict(indices=selected,logits=GRID[selected].tolist(),development_counts=counts.tolist()),indent=2)+'\n')
        return
    boot=np.random.default_rng(panel).integers(64,size=(10000,64))
    result={}
    for s,idx in enumerate(selected):
        for q in (0,1):
            a=obs[:,s,q];d=a[:,idx].astype(int)-a[:,default]
            result[f'{s}_{q}']=dict(default=int(a[:,default].sum()),selected=int(a[:,idx].sum()),
                possible_on_grid=int(a.any(1).sum()),delta_layouts=int(d.sum()),interval_layouts=np.quantile(d[boot].sum(1),[.025,.975]).tolist())
    (root/'final.json').write_text(json.dumps(dict(verified=sum(known),logits=GRID[selected].tolist(),systems=result),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('panel',type=int,choices=[510,514])
    a=p.parse_args();run(a.root,a.panel)
