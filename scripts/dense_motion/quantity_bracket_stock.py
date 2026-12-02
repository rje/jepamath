"""Compare extra one- or two-body demonstrations at new opening stocks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from dense_motion.quantity_direct_stock import fit_update

ARMS=('double','single')


def extend_movie(clip, key, pieces, slots):
    from dense_motion.quantity_shared_load_scene import measured_count, stock

    starting=2 if key['arriving'] else 5
    left_view=clip[:, :, ::-1].copy() if key['target_right'] else clip.copy()
    ref=left_view[0]
    initial=list(enumerate([0,1,2,0,1][:starting]))
    cargo=[0] if key['load']==1 else [1,2]
    if key['arriving']:
        final=initial+[(starting+i,piece) for i,piece in enumerate(cargo)]
    else:
        final=[item for item in initial if item[0] not in cargo]
    left_view[1]=stock(ref,pieces,slots,initial)
    left_view[-1]=stock(ref,pieces,slots,final)
    assert measured_count(left_view[1],ref)==starting and measured_count(left_view[-1],ref)==len(final)
    assert len(final)==starting+(1 if key['arriving'] else -1)*key['load']
    result=left_view[:,:,::-1].copy() if key['target_right'] else left_view
    assert np.array_equal(result[2:-1],clip[2:-1]) and np.array_equal(result[0],clip[0])
    return result


def train(data,output):
    file=data/'measured.npz'
    digest=hashlib.sha256(file.read_bytes()).hexdigest()
    assert digest==Path(__file__).with_name('bracket-stock-inputs.sha256').read_text().strip()
    output.mkdir(parents=True,exist_ok=True)
    stats={}
    with np.load(file) as f:
        for s in (0,1):
            for j,arm in enumerate(ARMS):
                x=torch.as_tensor(f[arm+'-x'][s],device='cuda')
                y=torch.as_tensor(f[arm+'-y'][s],device='cuda')
                net,metrics=fit_update(x,y,s,(2*s+j)*2500)
                stats[f'{s}-{arm}']=metrics
                torch.save(net.cpu().state_dict(),output/f'{s}-{arm}.pt')
    (output/'fit.json').write_text(json.dumps(dict(sha256=digest,summary=stats),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();train(a.data,a.output)
