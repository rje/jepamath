"""Compare chronological RGB evidence with parameter-matched endpoint replay."""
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
    with np.load(args.archive) as source:
        data = dict(source)
    images = data['rgb']
    if images.shape[1:] != (5, 39, 39, 3):
        raise ValueError('Expected five matched RGB patches per labeled region')
    data['draws'] = (8, 8, 8, 6, 6, 6, 6, 4, 4, 4, 4)
    replay = images[:, [0, 0, 0, 4, 4]]
    offset = 0
    for seed in (0, 1):
        for name, frames in [('faithful', images), ('replay', replay)]:
            data['rgb'] = frames
            fit(data, args.output, seed, False, offset, 800, arm=name)
            offset += 800


if __name__ == '__main__':
    main()
