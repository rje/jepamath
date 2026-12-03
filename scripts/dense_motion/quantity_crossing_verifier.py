"""Learn visual evidence that material departed from an observed location."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class DepartureVerifier(nn.Module):
    def __init__(self, frames=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3 * (frames + 1), 24, 5, stride=2, padding=2), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 3)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(288, 48), nn.SiLU(), nn.Linear(48, 1))

    def forward(self, pair):
        views = pair.unbind(dim=1)
        inputs = torch.cat((*views, views[0] - views[-1]), dim=1)
        return self.classifier(self.features(inputs)).flatten()


def tensor(images, device):
    return torch.from_numpy(np.ascontiguousarray(images)).to(device).permute(0, 1, 4, 2, 3).float() / 127.5 - 1


def choose_cutoff(probability, kind, episode, strata=None):
    strata = kind if strata is None else strata
    choices = []
    for threshold in np.linspace(.1, .9, 17):
        good = (probability >= threshold) == (kind == 0)
        accuracy = []
        for c in np.unique(strata):
            ids = np.unique(episode[strata == c])
            accuracy.append(float(np.mean([good[(strata == c) & (episode == i)].mean() for i in ids])))
        choices.append((min(accuracy), np.mean(accuracy), -abs(threshold - .5), threshold, accuracy))
    _, _, _, threshold, accuracy = max(choices)
    return float(threshold), accuracy


def fit(data, output, seed, shuffled, offset, steps, arm=None):
    torch.manual_seed(seed + 4281)
    rng = np.random.default_rng(seed + 4281)
    control = np.random.default_rng(seed + 11111)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    images, kind, ep, cal = (data[k] for k in ('rgb', 'kind', 'ep', 'cal'))
    model = DepartureVerifier(frames=images.shape[1]).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=.0006)
    groups = []
    strata = data.get("strata", kind)
    draws = data.get("draws", (16, 16, 16))
    training_groups = data.get("training_groups", range(len(draws)))
    for c, count in zip(training_groups, draws, strict=True):
        idx = np.flatnonzero((~cal) & (strata == c))
        _, counts = np.unique(ep[idx], return_counts=True)
        ids = np.unique(ep[idx])
        weights = 1. / counts[np.searchsorted(ids, ep[idx])]
        groups.append((idx, weights / weights.sum(), count))
    for step in range(1, steps + 1):
        idx = np.concatenate([rng.choice(ix, size=count, p=w) for ix, w, count in groups])
        patches = []
        for i in idx:
            y, x = rng.integers(0, 7, size=2)
            patch = images[i, :, y:y+33, x:x+33]
            patches.append(patch[:, :, ::-1] if rng.random() < .5 else patch)
        y = (kind[idx] == 0).astype(np.float32)
        if shuffled:
            y = y[control.permutation(len(y))]
        loss = F.binary_cross_entropy_with_logits(model(tensor(np.array(patches), device)), torch.from_numpy(y).to(device))
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if step % 100 == 0 or step == steps:
            print('operator_step', offset + step, flush=True)
    model.eval()
    ix = np.flatnonzero(cal)
    with torch.inference_mode():
        prob = np.concatenate([model(tensor(images[ii, :, 3:36, 3:36], device)).sigmoid().cpu().numpy()
                               for ii in np.array_split(ix, max(1, int(np.ceil(len(ix)/128))))])
    cut, accuracy = choose_cutoff(prob, kind[ix], ep[ix], strata[ix])
    name = f"{seed}-{'shuffle' if shuffled else 'faithful'}"
    if arm is not None:
        name = f"{seed}-{arm}"
    torch.save(model.cpu().state_dict(), output / f'{name}.pt')
    (output / f'{name}.json').write_text(json.dumps(dict(threshold=cut, calibration=accuracy, steps=steps, seed=seed)))


def append_negative_bank(data, path):
    """Append ordinary RGB patches while preserving the original recording split."""
    with np.load(path) as bank:
        for split in (True, False):
            ids = np.unique(bank['ep'][bank['cal'] == split])
            original = data['ep'][(data['cal'] == split) & (data['strata'] < 3)]
            if not np.isin(ids, original).all():
                raise ValueError('Negative examples must use the original real recording split')
        first = int(data['strata'].max()) + 1
        data['strata'] = np.concatenate([data['strata'], first + bank['hard'].astype(np.int8)])
        for key in ('rgb', 'ep', 'cal'):
            data[key] = np.concatenate([data[key], bank[key]])
        data['kind'] = np.concatenate([data['kind'], np.ones(len(bank['ep']), dtype=np.int8)])
        data['draws'] += (4, 4)
    return first, first + 1


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument('lesson', type=Path)
    arg.add_argument('output', type=Path)
    arg.add_argument('--simulation', type=Path, help='Add the simulation patch bank to each minibatch')
    arg.add_argument('--surface', type=Path, help='Compare fixed-surface negatives with equal stationary replay')
    arg.add_argument('--tool', type=Path, help='Compare real tool-motion negatives with equal surface replay')
    args = arg.parse_args()
    if args.tool and not args.surface:
        arg.error('--tool requires --surface')
    if args.surface and not args.simulation:
        arg.error('--surface requires --simulation')
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.lesson / 'lesson.npz') as archive:
        data = dict(archive)
    if args.simulation:
        with np.load(args.simulation) as simulation:
            if np.intersect1d(data['ep'], simulation['ep']).size:
                raise ValueError('Real recording identifiers overlap with simulation layout identifiers')
            strata = np.concatenate([data['kind'], simulation['kind'] + 3])
            data = {key: np.concatenate([value, simulation[key]]) for key, value in data.items()}
        data.update(strata=strata, draws=(8, 8, 8, 6, 6, 6, 6))
    if args.surface:
        faithful = append_negative_bank(data, args.surface)
        replay = (1, 1)
        if args.tool:
            replay = faithful
            faithful = append_negative_bank(data, args.tool)
        common = tuple(range(faithful[0]))
        offset = 0
        for seed in (0, 1):
            for name, extra_groups in [('faithful', faithful), ('replay', replay)]:
                data['training_groups'] = (*common, *extra_groups)
                fit(data, args.output, seed, False, offset, 800, arm=name)
                offset += 800
        return
    offset = 0
    for seed in (0, 1):
        for shuffled in (False, True):
            fit(data, args.output, seed, shuffled, offset, 800)
            offset += 800


if __name__ == '__main__':
    main()
