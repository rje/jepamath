"""Test whether the material-departure decision survives role-independent paint."""
import argparse
from pathlib import Path

import numpy as np

from dense_motion.quantity_crossing_verifier import fit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.archive) as archive:
        data = dict(archive)
    mask = data.pop('replace')
    ordinary = data.pop('ordinary_fit')
    faithful = data['rgb']
    if mask.sum() != len(ordinary) or np.any(mask & data['cal']):
        raise ValueError('Only matched fitting patches may be replaced')
    replay = faithful.copy()
    replay[mask] = ordinary
    data['draws'] = (8, 8, 8, 6, 6, 6, 6, 4, 4, 4, 4)
    offset = 0
    for seed in (0, 1):
        for name, rgb in [('faithful', faithful), ('replay', replay)]:
            data['rgb'] = rgb
            fit(data, args.output, seed, False, offset, 800, arm=name)
            offset += 800


if __name__ == '__main__':
    main()
