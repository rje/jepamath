"""Diagnose dependence on the supplied context tracks for four- and five-part chains."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from dense_motion.chain_length_score import BindingModel, batch_scores, describe, draws, model, patch_scores, read
from dense_motion.five_cap_transfer import counts


@torch.inference_mode()
def audit(root):
    bootstrap = draws(4, 16, 442937)
    comparisons = {}
    saved = np.load(root / 'final-layouts.npz')
    for seed in (0, 1):
        bank = read(root / 'held', seed)
        weights = torch.load(root.parent / 'turn-nudge/results' / f'{seed}-both.pt', map_location='cpu', weights_only=True)
        motion = BindingModel('raw').eval()
        motion.load_state_dict(weights['motion'])
        image = model().eval()
        image.load_state_dict(weights['appearance'])
        image_join = patch_scores(image, bank['patch'], 'full') < .5
        tracks = bank['x'].copy()
        for slots in (4, 3, 2):
            tracks[:, :, slots:, :] = 0
            predicted = counts(bank, (batch_scores(motion, tracks) < .5) & image_join)
            for (size, touching, n), pred in predicted.items():
                key = f'{seed}_{size}_{touching}_{n}'
                reference = saved[key + '_both']
                if slots == 4:
                    np.testing.assert_array_equal(pred, reference)
                truth = 1 + np.array(list(product((0, 1), repeat=n - 1))).sum(1)
                joint = (pred == truth).all(1)
                delta = joint.astype(float) - (reference == truth).all(1)
                comparisons[f'{key}_{slots}'] = dict(joint=describe(joint, bootstrap), change=describe(delta, bootstrap))
    (root / 'context.json').write_text(json.dumps(comparisons, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    audit(parser.parse_args().root)
