"""Fit three hidden inventory readers on the same single-transfer experience."""
from argparse import ArgumentParser
import json
from pathlib import Path
from dense_motion.quantity_stock_four import load
from dense_motion.quantity_learned_update import fit, InventoryReader
from dense_motion.quantity_scalar_memory import ScalarMemory

def main():
    parser = ArgumentParser()
    for name in ('single','higher','empty','destination'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    single = load(args.single,(1024,2,4,27,3))
    higher = load(args.higher,(128,2,4,27,3))
    empty = load(args.empty,(128,2,2,27,3))
    for j,kind in enumerate(('gru','fixed','learned')):
        target = args.destination/kind
        target.mkdir(parents=True,exist_ok=True)
        factory = InventoryReader if kind=='gru' else lambda: ScalarMemory(learned_retention=kind=='learned')
        for seed in (0,1):
            for arm in ('paired','shuffled','blind'):
                fit(single,seed,arm,target,vary_delay=True,higher_starts=higher,
                    empty_starts=empty,step_offset=j*18000,reader_factory=factory)
    (args.destination/'fit.json').write_text(json.dumps(dict(
        steps=3000,seeds=2,arms=3,conditions=['gru','fixed','learned'],training='one physical transfer only'))+'\n')
if __name__=='__main__':
    main()
