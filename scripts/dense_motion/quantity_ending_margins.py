"""Measure visual-unit distance margins for the registered cross-camera answer choices."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_exact_code import lessons
from dense_motion.quantity_operator_fit import AffineUpdate


@torch.inference_mode()
def measure(root, section, bank, heads):
    torch.set_num_threads(1)
    exam = root / section
    source = exam / 'perception'
    ids = json.loads((source / 'admission.json').read_text())['selected']
    values = []
    for ident in ids:
        with np.load(source / 'features' / f'{ident}.npz') as data:
            values.append(data['emb'][:, 0, :, 0])
    memory, cards, _, cells = lessons(ids, np.stack(values), bank)
    result = []
    for label, weights in heads.items():
        for seed in range(2):
            model = AffineUpdate().eval()
            model.load_state_dict(torch.load(weights / f'{seed}-proper.pt', map_location='cpu', weights_only=True))
            for start, demo in [(1, 2), (2, 1)]:
                for direction in [-1, 1]:
                    margins = []
                    for i, bank_cards in enumerate(cards):
                        ordered = torch.tensor(memory[i, bank_cards, seed], dtype=torch.float32)
                        prediction = model(ordered[demo], ordered[demo + direction], ordered[start]).mean().item()
                        other = cells != cells[i]
                        answers = np.take_along_axis(memory[other, :, seed, 0], cards[other], axis=1)
                        distance = abs(answers - prediction)
                        target = start + direction
                        correct = distance[:, target].copy()
                        distance[:, target] = np.inf
                        margins.extend(distance.min(axis=1) - correct)
                    margin = np.asarray(margins)
                    result.append(dict(head=label, seed=seed, start=start+4, direction=direction,
                                       comparisons=len(margin), mean=float(margin.mean()),
                                       median=float(np.median(margin)), nonpositive=float(np.mean(margin<=0))))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    for section, bank in [('development',722),('independent',752)]:
        if not (root / section / 'visual/scores.json').exists():
            continue
        data = measure(root, section, bank, {'ending_only':root/'results',
                                             'previous':root.parent/'quantity-inferred-code/results'})
        (root / section / 'continuous-margins.json').write_text(json.dumps(data, indent=2)+'\n')
