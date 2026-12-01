"""Collect the registered physical unions for the two-operand experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from dense_motion.quantity_union_inputs import sample


def collect(home, bank):
    prerequisite = home/'quantity-union-foil-refill/perception/perception.json'
    if bank == 762:
        prerequisite = home/'quantity-binary-addition/development/decision.json'
    if bank == 766:
        prerequisite = home/'quantity-worked-operation/vocabulary.json'
    elif bank == 768:
        prerequisite = home/'quantity-worked-operation/development/decision.json'
    elif bank == 770:
        prerequisite = home/'quantity-two-step-binary/development/decision.json'
    elif bank == 792:
        prerequisite = home/'quantity-context-density/independent/operation/decision.json'
    elif bank == 798:
        prerequisite = home/'quantity-movie-votes/independent/operation/decision.json'
    if not prerequisite.exists() or not json.loads(prerequisite.read_text())['qualified']:
        return
    root = home/f'quantity-binary-{bank}'
    root.mkdir(exist_ok=True)
    manifest = root/'admission.json'
    if manifest.exists():
        return
    rows = []
    accepted = [[] for _ in range(4)]
    with ProcessPoolExecutor(8) as pool:
        for first in range(0, 96, 8):
            draws = [(root, c, k, bank) for c in range(4) if len(accepted[c]) < 6
                     for k in range(first, first+8)]
            if not draws:
                break
            for row in pool.map(sample, draws):
                rows.append(row)
                if row['qualified']:
                    accepted[row['cell']].append(row['ident'])
    ids = [ident for group in accepted for ident in group[:6]]
    result = dict(qualified=len(ids)==24, selected=ids, per_cell=list(map(len,accepted)), rows=rows)
    tmp = manifest.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(manifest)
    print(bank, result['qualified'], result['per_cell'], len(rows), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('home', type=Path)
    parser.add_argument('bank',type=int,choices=[758,760,762,766,768,770,792,798],nargs='+')
    args = parser.parse_args()
    for bank in args.bank:
        collect(args.home.resolve(), bank)
