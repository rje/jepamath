"""Bootstrap paired changes while keeping both movers and sampling spans together."""

import argparse, json
from pathlib import Path
import numpy as np
from inventory_static.model import read
from mover_identity.train import ARMS, METHODS
from motion_grouping.analyze import describe


def analyze(root):
    ids = np.array(
        [
            v["seed"]
            for m in sorted((root / "test").glob("cell-*/manifest.json"))
            for v in read(m)["rows"]
        ]
    )
    qty = 5 + ids // 4 % 2
    assert len(np.unique(ids)) == len(ids) == 128
    rng = np.random.default_rng(217319)
    groups = [
        np.flatnonzero(((ids - 217000000) // 10000 == c) & (ids % 8 == k))
        for c in range(4)
        for k in range(8)
    ]
    assert all(len(g) == 4 for g in groups)
    blocks = [rng.choice(g, size=(10000, 4)) for g in groups]
    out = {}
    for s in (0, 1):
        arrays = {}
        base = None
        for arm in ARMS:
            with np.load(root / "results" / f"plain{s}-{arm}.npz") as z:
                assert np.array_equal(ids, z["ids"])
                x = z["scores"]
            assert x.shape == (128, 2, 2, 5, 9) and (x >= 0).all()
            if base is None:
                base = x[:, :, :, 2:].copy()
            else:
                assert np.array_equal(base, x[:, :, :, 2:])
            assert np.array_equal(x[:, 0, :, 1:4], x[:, 1, :, 1:4])
            if arm == "static":
                assert np.array_equal(x[:, :, :, 0], x[:, :, :, 1])
            ti, tu, fi, fu, n, p, m, j, missing = np.moveaxis(x, -1, 0)
            assert (
                (n == qty[:, None, None, None]).all()
                and (m <= np.minimum(p, n)).all()
                and (ti <= tu).all()
                and (fi <= fu).all()
            )
            iou = ti / tu
            foil = fi / fu
            identity = ((iou > 0.5) & (iou > foil)).all(2).astype(float)
            ok = (p == n) & (m == n)
            arrays[arm] = dict(
                identity=identity,
                overlap=iou.mean(2),
                every=ok.mean(2),
                both=ok.all(2).astype(float),
                joined=j.mean(2),
            )
        panels = {}
        for subset, nobj in [("all", None), ("five", 5), ("six", 6)]:
            take = np.arange(128) if nobj is None else np.flatnonzero(qty == nobj)
            draws = np.concatenate(
                [
                    b
                    for g, b in zip(groups, blocks)
                    if nobj is None or qty[g[0]] == nobj
                ],
                axis=1,
            )
            local = np.searchsorted(take, draws)

            def stat(v):
                return describe(v[take], local)

            results = {}
            for arm, metrics in arrays.items():
                for k, method in enumerate((*METHODS, "short_difference")):
                    name = arm + "_" + method
                    results[name] = {
                        span: {
                            metric: stat(arr[:, i, k])
                            for metric, arr in metrics.items()
                        }
                        for i, span in enumerate(("normal", "quarter"))
                    }
                    results[name]["identity_change"] = stat(
                        metrics["identity"][:, 1, k] - metrics["identity"][:, 0, k]
                    )
            checks = {}
            for i, span in enumerate(("normal", "quarter")):
                h = arrays["history"]
                checks[span] = dict(
                    mask_gain=stat(h["every"][:, i, 0] - h["every"][:, i, 3]),
                    versus_long_rule=stat(h["every"][:, i, 0] - h["every"][:, i, 2]),
                    versus_short_rule=stat(h["every"][:, i, 0] - h["every"][:, i, 4]),
                    identity_over_random=stat(
                        h["identity"][:, i, 0] - arrays["random"]["identity"][:, i, 0]
                    ),
                )
            panels[subset] = dict(systems=results, contrasts=checks)
        p = panels["all"]["systems"]["history_learned"]
        out[s] = dict(
            panels=panels,
            normal_pass=p["normal"]["identity"][1] > 0.75,
            quarter_pass=p["quarter"]["identity"][1] > 0.75,
            tolerance_pass=p["identity_change"][1] > -0.05,
        )
        print(s, p, flush=True)
    (root / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    analyze(**vars(p.parse_args()))
