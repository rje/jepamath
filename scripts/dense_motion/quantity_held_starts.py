"""Compare properly witnessed versus shuffled reveals at extreme starting stocks."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import torch

from dense_motion.quantity_direct_stock import fit_update


def make_lesson(clip, key, pieces, slots):
    from dense_motion.quantity_shared_load_scene import measured_count,stock
    starting=1 if key['arriving'] else 6
    view=clip[:,:,::-1].copy() if key['target_right'] else clip.copy()
    initial=list(enumerate([0,1,2,0,1,2][:starting]))
    cargo=[0] if key['load']==1 else [1,2]
    final=initial+[(starting+j,i) for j,i in enumerate(cargo)] if key['arriving'] else [item for item in initial if item[0] not in cargo]
    view[1]=stock(view[0],pieces,slots,initial)
    view[-1]=stock(view[0],pieces,slots,final)
    assert measured_count(view[1],view[0])==starting
    assert measured_count(view[-1],view[0])==len(final)==starting+(key['load'] if key['arriving'] else -key['load'])
    result=view[:,:,::-1].copy() if key['target_right'] else view
    assert np.array_equal(result[2:9],clip[2:9])
    return result


def train(data,output):
    path=data/'measured.npz'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==Path(__file__).with_name('held-starts-inputs.sha256').read_text().strip()
    output.mkdir(parents=True,exist_ok=True);summary={}
    with np.load(path) as f:
        for seed in (0,1):
            x=torch.as_tensor(f['x'][seed],device='cuda')
            for index,arm in enumerate(('paired','shuffled')):
                y=torch.as_tensor(f[arm][seed],device='cuda')
                net,stats=fit_update(x,y,seed,(seed*2+index)*2500)
                summary[f'{seed}-{arm}']=stats
                torch.save(net.cpu().state_dict(),output/f'{seed}-{arm}.pt')
    (output/'fit.json').write_text(json.dumps(dict(sha256=digest,summary=summary),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('data',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();train(a.data,a.output)
