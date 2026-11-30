"""Compare physically repainted and original views at identical candidate coordinates."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import torch

from dense_motion.appearance_lesson_fit import augment, inputs, model, read, save, verify

ARMS = ('familiar', 'varied')
END = 8000


def prepare(root):
    dest = root / 'upload'
    dest.mkdir(exist_ok=True)
    proof = {}
    for seed in (0, 1):
        b = read(root/'train', seed)
        ids = b['ids']
        assert len(set(ids)) == len(ids) == 192 and (ids//1000000 == 456).all()
        key = b['key']
        assert len(np.unique(key, axis=0)) == len(key)
        pools = [np.flatnonzero(key[:,0] == ident) for ident in ids]
        n = np.array([len(ix) for ix in pools])
        assert min(n) > 0
        table = np.zeros((len(ids), max(n)), np.int32)
        for i, ix in enumerate(pools):
            table[i,:len(ix)] = ix
        counts = [json.loads((root/'train'/f'audit-{c}.json').read_text())['counts'][seed] for c in range(4)]
        totals = {k:sum(row.get(k,0) for row in counts) for k in ('candidates','unreadable','disagree','joined','separate')}
        assert totals['joined'] + totals['separate'] == len(key)
        assert len(key) > .9*totals['candidates']
        assert min(totals['joined'], totals['separate']) > 1000
        delta = (b['patch'][:,:3]!=b['varied'][:,:3]).any((1,2,3))
        assert delta.mean()>.95
        replay = read(root.parent/'turn-nudge/upload', seed)
        ok = np.flatnonzero(np.isfinite(replay['y']))
        rng = np.random.default_rng(456712 + seed)
        choices = rng.choice(ok, size=min(8192,len(ok)),replace=False)
        np.savez_compressed(dest/f'{seed}.npz',patch=b['patch'],varied=b['varied'],y=b['y'].astype(np.float32),
                            pool=table,n=n,replay=replay['patch'][choices],prior_y=replay['y'][choices].astype(np.float32))
        w = torch.load(root.parent/'turn-nudge/results'/f'{seed}-both.pt', weights_only=True,map_location='cpu')
        save(dest/f'{seed}-start.pt', w['appearance'])
        proof[seed] = dict(layouts=len(ids), rows=len(key), changed=int(delta.sum()), replay=len(choices), **totals)
    (root/'coverage.json').write_text(json.dumps(proof,indent=2)+'\n')
    hashes = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(dest.iterdir())}
    assert len(hashes)==4
    Path(__file__).with_name('painted-appearance-lock.json').write_text(json.dumps(hashes,indent=2)+'\n')


def train(root,out):
    verify(root,'painted-appearance-lock.json')
    out.mkdir(exist_ok=True,parents=True)
    for seed in (0,1):
        b = np.load(root/f'{seed}.npz')
        views = [inputs(torch.from_numpy(b[k]).cuda(),'full') for k in ('patch','varied','replay')]
        y, prior_y = [torch.from_numpy(b[k]).cuda() for k in ('y','prior_y')]
        table, sizes = b['pool'], b['n']
        for j,arm in enumerate(ARMS):
            if (out/f'{seed}-{arm}-{END}.pt').exists():continue
            rng = np.random.default_rng(456922 + seed)
            net = model().cuda()
            net.load_state_dict(torch.load(root/f'{seed}-start.pt',weights_only=True,map_location='cpu'))
            opt = torch.optim.AdamW(net.parameters(),lr=.00015)
            for step in range(1,END+1):
                layouts = rng.integers(len(sizes),size=64)
                ix = table[layouts,(rng.random(64)*sizes[layouts]).astype(int)]
                old = rng.integers(len(prior_y),size=32)
                varied = torch.from_numpy(rng.permutation(64)<32).cuda()
                fresh = torch.where(varied[:,None,None,None],views[j][ix],views[0][ix])
                features = torch.cat((fresh,views[2][old]))
                flips = torch.from_numpy(rng.random((2,96))<.5).cuda()
                target = torch.cat((y[ix],prior_y[old]))
                loss = torch.nn.functional.binary_cross_entropy_with_logits(net(augment(features,flips)).flatten(),target)
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%500==0:
                    assert torch.isfinite(loss)
                    print('appearance_step',(2*seed+j)*END+step,seed,arm,float(loss.detach()),flush=True)
                if step in (2000,END):save(out/f'{seed}-{arm}-{step}.pt',net.state_dict())


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',nargs='?',type=Path)
    a=p.parse_args()
    if a.out:train(a.root,a.out)
    else:prepare(a.root)
