"""Evaluate all crossed minibatch schedules without picking a preferred refit."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from cross_movie.lesson import load_data, net_from
from cross_movie.evaluate import encode
from metric_geometry.score import squared_margin
from motion_grouping.analyze import describe
from quantity_material.analyze import outcomes


@torch.inference_mode()
def run(root):
    home = root.parent
    study = home / "paired-emptying"
    schedules = (321711, 321712, 333551, 333552)
    rng = np.random.default_rng(302761)
    draws = np.concatenate(
        [rng.integers(i * 16, (i + 1) * 16, (10000, 16)) for i in range(4)], 1
    )
    stat = lambda x: describe(x.reshape(64, -1).mean(1), draws)
    with np.load(study / "validation/trials.npz") as z:
        hv = z["ids"]
        ix = z["indices"]
    methods = {}
    out = {}
    save = {}
    for s in (0, 1):
        x, v, _, ids = load_data(study / "features/validation", s, "cpu")
        assert np.array_equal(ids, hv)
        ex, ev, _, ei = load_data(home / "cross-movie/data/edit", s, "cpu")
        scores = {}
        methods[s] = {}
        for k in schedules:
            original = k == 321711 + s
            f = (
                study / "results" / f"paired-{s}.pt"
                if original
                else root / "results" / f"paired-{s}-schedule{k}.pt"
            )
            net = net_from(f, "cpu")
            he = encode(net, x, v).numpy()[:, 0]
            q, p, n = he[ix].transpose(1, 0, 2)
            hm = ((q - n) ** 2).sum(-1) - ((q - p) ** 2).sum(-1)
            held = float(((hm > 0) + 0.5 * (hm == 0)).mean())
            m = encode(net, ex, ev)
            raw = squared_margin(
                m[:, :6].reshape(128, 2, 3, 32),
                m[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 32),
            ).numpy()
            if original:
                with np.load(study / f"edit-choices-{s}.npz") as z:
                    assert np.array_equal(
                        z["ids"].astype(str), ei.astype(str)
                    ) and np.array_equal(np.sign(z["paired"]), np.sign(raw))
            metrics = outcomes(raw)
            scores[k] = metrics["both"]
            methods[s][k] = dict(
                held=held,
                **{
                    j: stat(metrics[j])
                    for j in ("both", "enlarged_five", "added_six", "order")
                },
            )
            save[f"s{s}_{k}"] = raw
        out[s] = scores
    by = {k: stat(out[0][k] - out[1][k]) for k in schedules}
    mean = stat(np.mean([out[0][k] - out[1][k] for k in schedules], axis=0))
    ranges = {
        s: [
            min(m["both"][0] for m in v.values()),
            max(m["both"][0] for m in v.values()),
        ]
        for s, v in methods.items()
    }
    result = dict(
        systems=methods,
        within_system_ranges=ranges,
        between_system=by,
        mean_gap=mean,
        stable=all(v[0] > 0 for v in by.values()) and mean[0] > 0.08 and mean[1] > 0,
    )
    (root / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(root / "decisions.npz", ids=ei, **save)
    print(ranges, mean, result["stable"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
