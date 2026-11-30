"""Balance visual cue agreement while retaining every anchor and candidate camera."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from paired_emptying.audit import measurements

CUES = ("area", "perimeter", "largest_piece_area")


def groups(ids, cell, relation, dist):
    for i in range(len(ids)):
        directions = np.unique(relation[i][abs(relation[i]) == 1])
        for c in range(4):
            same = np.flatnonzero((relation[i] == 0) & (ids != ids[i]) & (cell == c))
            for direction in directions:
                different = np.flatnonzero((relation[i] == direction) & (cell == c))
                assert len(same) and len(different)
                pos = np.repeat(same, len(different))
                neg = np.tile(different, len(same))

                def cue(d):
                    margin = d[i, neg] - d[i, pos]
                    return (margin > 0) + 0.5 * (margin == 0)

                hits = {k: cue(d) for k, d in dist.items()}
                x = np.stack([hits[k] - 0.5 for k in CUES], axis=1)
                yield i, pos, neg, x, hits, 64 // (4 * len(directions))


def run(root, weight_path, fit=False):
    ids, cell, rel, dist = measurements(root)
    g = lambda: groups(ids, cell, rel, dist)
    if fit:
        assert len(ids) == 64
        blocks = [(x, n / (64 * len(ids))) for _, _, _, x, _, n in g()]

        def objective(t):
            loss = 0.0
            grad = np.zeros_like(t)
            for x, w in blocks:
                z = x @ t
                loss += w * (logsumexp(z) - np.log(len(z)))
                grad += w * (softmax(z) @ x)
            return loss, grad

        opt = minimize(
            objective, np.zeros(3), jac=True, method="L-BFGS-B", bounds=[(-6, 6)] * 3
        )
        assert opt.success
        weight_path.write_text(
            json.dumps(
                dict(cues=CUES, tilt=opt.x.tolist(), pilot_ids=ids.tolist()), indent=2
            )
            + "\n"
        )
    registry = json.loads(weight_path.read_text())
    assert tuple(registry["cues"]) == CUES and (
        fit or not set(registry["pilot_ids"]) & set(ids)
    )
    tilt = np.asarray(registry["tilt"])
    rng = np.random.default_rng(318849)
    trials = []
    observed = {k: [] for k in dist}
    ess = []
    for i, pos, neg, x, hits, n in g():
        prob = softmax(x @ tilt)
        ess.append(1 / (len(prob) * (prob @ prob)))
        choice = rng.choice(len(prob), size=n, p=prob)
        trials.extend(zip(np.full(n, i), pos[choice], neg[choice], strict=True))
        for k in dist:
            observed[k].extend(hits[k][choice])
    ix = np.array(trials)
    assert np.array_equal(np.bincount(ix[:, 0]), np.full(len(ids), 64))
    assert np.all(rel[ix[:, 0], ix[:, 1]] == 0) and np.all(
        abs(rel[ix[:, 0], ix[:, 2]]) == 1
    )
    assert np.all(cell[ix[:, 1]] == cell[ix[:, 2]])
    acc = {k: float(np.mean(v)) for k, v in observed.items()}
    bycell = {
        k: [float(np.asarray(v)[cell[ix[:, 0]] == c].mean()) for c in range(4)]
        for k, v in observed.items()
    }
    summary = dict(
        layouts=len(ids),
        trials=len(ix),
        distinct_triplets=len(np.unique(ix, axis=0)),
        tilt=tilt.tolist(),
        accuracy=acc,
        by_camera=bycell,
        mean_effective_fraction=float(np.mean(ess)),
        passed=all(0.45 <= v <= 0.55 for v in acc.values())
        and all(0.40 <= t <= 0.60 for v in bycell.values() for t in v)
        and float(np.mean(ess)) >= 0.25,
    )
    np.savez_compressed(root / "trials.npz", ids=ids, indices=ix)
    (root / "balance.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("weight_path", type=Path)
    p.add_argument("--fit", action="store_true")
    run(**vars(p.parse_args()))
