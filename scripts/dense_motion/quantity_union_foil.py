"""Independently check visual grounding through eight before training a binary operation."""
import argparse
import json
from pathlib import Path

from concurrent.futures import ProcessPoolExecutor

from dense_motion.quantity_range import extract, prepare, render
from dense_motion.quantity_range_score import score
from dense_motion.quantity_visual_code_score import project_units


def fill_six_per_camera(source, bank):
    (source/'films').mkdir(parents=True, exist_ok=True)
    (source/'features').mkdir(exist_ok=True)
    valid = [[] for _ in range(4)]
    attempts = [0]*4
    with ProcessPoolExecutor(8) as pool:
        for first in range(0, 96, 8):
            draws = [(source, bank, cell, k, 5) for cell in range(4) if len(valid[cell]) < 6
                     for k in range(first, first+8)]
            if not draws:
                break
            list(pool.map(render, draws))
            for _, _, cell, k, _ in draws:
                attempts[cell] += 1
                ident = bank*1000000+cell*10000+k
                if (source/'films'/f'{ident}.npz').exists():
                    valid[cell].append(ident)
    ids = [i for row in valid for i in row[:6]]
    meets = all(len(row)>=6 for row in valid)
    (source/'admission.json').write_text(json.dumps(dict(qualified=meets, selected=ids,
        usable=list(map(len, valid)), attempted=attempts), indent=2)+'\n')
    if meets:
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(extract, [(source, i) for i in ids]))


def run(home, refill=False):
    pilot = json.loads((home/'quantity-union-pilot/admission.json').read_text())
    if not pilot['qualified']:
        return
    bank = 756 if refill else 754
    source = home/('quantity-union-foil-refill' if refill else 'quantity-union-foil')
    if refill:
        fill_six_per_camera(source, bank)
    else:
        prepare(source, bank, first=5)
    admission = json.loads((source/'admission.json').read_text())
    if not admission['qualified']:
        return
    target = source/'perception'
    project_units(home, source, admission, target)
    score(target, bank, include_operator=False, lowest=5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('home', type=Path)
    parser.add_argument('--refill', action='store_true')
    args = parser.parse_args()
    run(args.home.resolve(), args.refill)
