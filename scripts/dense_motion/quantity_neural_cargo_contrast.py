"""Fit the existing stock predictor on matched original-size and wider cargo lessons."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_direct_stock import fit_update

ARMS = ('practice', 'wide', 'swapped')


def train(data, output):
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    expected = Path(__file__).with_name('neural-cargo-contrast-inputs.sha256').read_text().strip()
    if digest != expected:
        raise ValueError('The measurement file differs from the registered training input')
    output.mkdir(parents=True, exist_ok=True)
    metrics = {}
    with np.load(data) as records:
        for seed in range(2):
            for index, arm in enumerate(ARMS):
                x = torch.as_tensor(records[arm + '_x'][seed], device='cuda')
                y = torch.as_tensor(records[arm + '_y'][seed], device='cuda')
                assert x.shape == (896, 3) and y.shape == (896,)
                net, scores = fit_update(x, y, seed, (3 * seed + index) * 2500)
                key = f'{seed}-{arm}'
                metrics[key] = scores
                torch.save(net.cpu().state_dict(), output / (key + '.pt'))
    (output / 'fit.json').write_text(json.dumps({'sha256': digest, 'metrics': metrics}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    train(args.data, args.output)
