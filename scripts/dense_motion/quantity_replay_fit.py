"""Learn from the same single transfer at five playback rates."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from dense_motion.quantity_learned_update import fit
from dense_motion.quantity_scalar_memory import ScalarMemory

def load(path,n,cases):
    with np.load(path) as f:
        start,target=f['start'],f['target']
        rates=[f['x'+str(t)] for t in (18,22,27,34,40)]
    assert start.shape==target.shape==(n,2,cases)
    for x,t in zip(rates,(18,22,27,34,40)):
        assert x.shape==(n,2,cases,t,3) and np.isfinite(x).all()
    return dict(x=rates[2],start=start,target=target,rates=rates)

def main():
    p=ArgumentParser();p.add_argument('data',type=Path);p.add_argument('dest',type=Path)
    a=p.parse_args();a.dest.mkdir(parents=True,exist_ok=True)
    single=load(a.data/'ordinary.npz',1024,4)
    higher=load(a.data/'higher.npz',128,4)
    empty=load(a.data/'zero.npz',128,2)
    for seed in (0,1):
        for arm in ('paired','shuffled','blind'):
            fit(single,seed,arm,a.dest,vary_delay=True,higher_starts=higher,empty_starts=empty,
                reader_factory=lambda:ScalarMemory(True))
    (a.dest/'fit.json').write_text(json.dumps(dict(lengths=[18,22,27,34,40],steps=3000,seeds=2))+'\n')
if __name__=='__main__':
    main()
