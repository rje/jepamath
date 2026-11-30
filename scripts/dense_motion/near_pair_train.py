"""Compare wide versus close independent motion, with identical replay and rigid foils."""
import argparse
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import torch
from dense_motion.model import DenseMotion,loss

ARMS=('wide','near')


def pack(root):
    from dense_motion.data import window
    from motion_grouping.footprints import motion_target
    from motion_affinity.data import label_map
    dest=root/'upload'
    dest.mkdir(exist_ok=True)
    for c in range(4):
        old=np.load(root.parent/'thin-motion/upload'/f'{c}.npz')
        data={k:list(old[k][old['thin']]) for k in ('im','label','keep')}
        groups={'old':list(range(len(data['im']))), 'near':[], 'wide':[], 'rigid':[]}
        src=root/f'cell-{c}'
        rows=json.loads((src/'manifest.json').read_text())['rows']
        assert len(rows)==64
        for row in rows:
            sid=row['seed'];assert sid//1000000==393
            with np.load(src/f'{sid}.npz') as z:
                for arm in (*ARMS,'rigid'):
                    clips=z[arm]
                    masks=np.stack([motion_target(clip) for clip in clips])
                    np.testing.assert_array_equal(masks,z[arm+'_masks'])
                    assert not (masks.sum(0)>1).any()
                    groups[arm].append(len(data['im']))
                    data['im'].append(clips[0,0]);data['keep'].append(window(z));data['label'].append(label_map(masks).astype(np.uint8))
        np.savez_compressed(dest/f'{c}.npz',**data,**groups)
    for s in (0,1):
        shutil.copy(root.parent/'thin-motion/results'/f'thin-{s}.pt',dest/f'start-{s}.pt')
    files=sorted(dest.glob('*'))
    assert len(files)==6
    book={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (root/'fit-lock.json').write_text(json.dumps(book,indent=2)+'\n')


def train(data,out):
    out.mkdir(exist_ok=True,parents=True)
    book=json.loads(Path(__file__).with_name('near-pair-lock.json').read_text())
    arrays={k:[] for k in ('im','label','keep')}
    groups={k:[] for k in ('old',*ARMS,'rigid')}
    offset=0
    for name,sha in book.items():
        p=data/name
        assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
        if p.suffix=='.pt':continue
        with np.load(p) as z:
            for k in arrays:arrays[k].append(z[k])
            for k in groups:groups[k].extend(offset+z[k])
            offset+=len(z['im'])
    images,labels,masks=[torch.from_numpy(np.concatenate(arrays[k])).cuda() for k in ('im','label','keep')]
    groups={k:np.asarray(v) for k,v in groups.items()}
    assert len(groups['wide'])==len(groups['near'])==len(groups['rigid'])==256
    for s in (0,1):
        for j,arm in enumerate(ARMS):
            torch.manual_seed(393037+s)
            rng=np.random.default_rng(393092+s)
            net=DenseMotion().cuda().to(memory_format=torch.channels_last)
            net.load_state_dict(torch.load(data/f'start-{s}.pt',weights_only=True,map_location='cpu'))
            opt=torch.optim.AdamW(net.parameters(),lr=.0003)
            for step in range(1,1501):
                ix=np.concatenate([rng.choice(groups[k],size=n) for k,n in [('old',8),(arm,6),('rigid',2)]])
                ix=torch.from_numpy(ix).cuda()
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):pred=net(images[ix])
                l=loss(pred,labels[ix],masks[ix])
                l.backward();opt.step()
                if step%100==0:print('pair_step',3000*s+1500*j+step,float(l.detach()),flush=True)
            assert torch.isfinite(l)
            torch.save(net.cpu().state_dict(),out/f'{arm}-{s}.pt')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.out:train(a.root,a.out)
    else:pack(a.root)
