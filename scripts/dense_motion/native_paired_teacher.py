"""Measure whether a stronger native video supplies correct targets for weak mistakes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.constant_area_fit import PairReader
from dense_motion.native_strong_separation import paired_rows

FIELDS = ('edges', 'both_labeled', 'agree', 'eligible', 'weak_errors', 'repairs',
          'regressions', 'rotated_repairs', 'strong_correct', 'weak_correct')


def decision_counts(weak, strong, shuffled, weak_label, strong_label):
    assert weak.shape == strong.shape == shuffled.shape == weak_label.shape == strong_label.shape
    finite = np.isfinite(weak_label) & np.isfinite(strong_label)
    valid = finite & (weak_label == strong_label)
    target = weak_label[valid] == 0
    before = (weak[valid] > 0) == target
    after = (strong[valid] > 0) == target
    wrong_view = (shuffled[valid] > 0) == target
    certain = abs(strong[valid]) >= np.log(4)
    wrong_certain = abs(shuffled[valid]) >= np.log(4)
    return np.array([weak.size, finite.sum(), valid.sum(), len(target), (~before).sum(),
                     (~before & after & certain).sum(), (before & ~after & certain).sum(),
                     (~before & wrong_view & wrong_certain).sum(), after.sum(), before.sum()])


def summarize(counts, indices):
    totals = dict(zip(FIELDS, counts.sum(0).tolist()))
    n = counts[:, 3]
    usable = n > 0
    weak_wrong = counts[:, 4]
    per_layout = np.divide(counts, n[:, None], out=np.zeros_like(counts, dtype=float),
                           where=usable[:, None])
    # Missing layouts contribute zero to the fixed bank-wide contrast.
    advantage = per_layout[:, 5] - per_layout[:, 7]
    ci = np.quantile(advantage[indices].mean(1), [.025, .975]).tolist()
    eligible = int(usable.sum())
    repair = np.divide(counts[:, 5], weak_wrong, out=np.zeros(96), where=weak_wrong > 0)
    corrected_fraction = float(repair[weak_wrong > 0].mean()) if (weak_wrong > 0).any() else 0.
    agreement = totals['agree']/max(1, totals['both_labeled'])
    gains = per_layout[usable].mean(0) if eligible else np.zeros(len(FIELDS))
    net = float(gains[8]-gains[9])
    gate = (eligible >= 90 and agreement >= .95 and corrected_fraction >= .20
            and gains[5] > 0 and gains[5] >= 3*gains[6] and ci[0] > 0)
    return dict(layouts=eligible, layouts_with_weak_errors=int((weak_wrong > 0).sum()),
                totals=totals, film_agreement=agreement, confident_fraction_of_weak_errors=corrected_fraction,
                mean_all_pairs_repaired=float(gains[5]), mean_all_pairs_harmed=float(gains[6]),
                gross_weak_accuracy=float(gains[9]), gross_strong_accuracy=float(gains[8]),
                total_accuracy_gain=net, rotated_repair_advantage=float(advantage.mean()),
                rotated_repair_interval=ci, qualifies=bool(gate))


@torch.inference_mode()
def assess(root, panel):
    home = root.parent
    heads = []
    for seed in (0, 1):
        net = PairReader()
        net.load_state_dict(torch.load(home/'native-forecast-groups/results'/f'{seed}-forecast.pt',
                                       map_location='cpu', weights_only=True))
        heads.append(net.eval())
    by_layout = np.zeros((96, 2, 2, len(FIELDS)), int)
    for i in range(96):
        c, rank = divmod(i, 24)
        rows = paired_rows(home, panel, panel*1000000+c*200000+rank*1000)
        if rows is None:
            continue
        worlds = sorted({key[-1] for key in rows[0]})
        for seed, paint, turn in np.ndindex(2, 2, 2):
            logits, labels = [], []
            ref = rows[0][seed, paint, turn, 0, worlds[0]]['pair']
            for sample in rows:
                films = [sample[seed, paint, turn, 0, w] for w in worlds]
                for row in films:
                    np.testing.assert_array_equal(row['pair'], ref)
                x = np.stack([row['single_forecast'][0] for row in films])
                logits.append(heads[seed](torch.from_numpy(x)).numpy())
                labels.append(np.stack([row['y'] for row in films]))
            weak, strong = logits
            by_layout[i, seed, paint] += decision_counts(weak, strong, np.roll(strong, -1, axis=0),
                                                         labels[0], labels[1])
    rng = np.random.default_rng(panel)
    indices = rng.integers(96, size=(10000, 96))
    systems = {f'{s}_{q}': summarize(by_layout[:, s, q], indices) for s, q in np.ndindex(2, 2)}
    result = dict(panel=panel, systems=systems, qualifies=all(systems[f'{s}_1']['qualifies'] for s in (0, 1)))
    (root/f'{panel}.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('panel', type=int, choices=(509, 511))
    args = p.parse_args()
    assess(args.root, args.panel)
