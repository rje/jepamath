"""Compare broader sensor alignment and size-diverse single-event experience."""
from argparse import ArgumentParser
from pathlib import Path
import json
from dense_motion.quantity_learned_update import fit
from dense_motion.quantity_stock_four import load
from dense_motion.quantity_scalar_memory import ScalarMemory

def main():
    p=ArgumentParser()
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    single=load(a.source/'ordinary.npz',(1024,2,4,27,3))
    higher=load(a.source/'higher.npz',(128,2,4,27,3))
    zero=load(a.source/'zero.npz',(128,2,2,27,3))
    for index,name in enumerate(('aligned','large','varied')):
        size=None if name=='aligned' else load(a.source/(name+'.npz'),(192,2,2,26,3))
        dest=a.output/name;dest.mkdir(parents=True,exist_ok=True)
        for seed in (0,1):
            for arm in ('paired','shuffled','blind'):
                fit(single,seed,arm,dest,vary_delay=True,higher_starts=higher,empty_starts=zero,
                    step_offset=18000*index,reader_factory=lambda: ScalarMemory(True),size_examples=size)
    (a.output/'fit.json').write_text(json.dumps(dict(conditions=['aligned','large','varied'],seeds=2,steps=3000))+'\n')
if __name__=='__main__':
    main()
