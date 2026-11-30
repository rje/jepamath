"""Compare paired mover identity and recovered instances on whole held-out layouts."""

import argparse, json
from pathlib import Path
import numpy as np
from inventory_static.model import read
from motion_grouping.analyze import describe
from mover_identity.train import ARMS, METHODS


def analyze(root):
    ids = np.array(
        [
            v["seed"]
            for m in sorted((root / "test").glob("cell-*/manifest.json"))
            for v in read(m)["rows"]
        ]
    )
    assert len(np.unique(ids)) == len(ids) == 128
    cell = (ids - 215000000) // 10000
    qty = 5 + (ids // 4) % 2
    rng = np.random.default_rng(215933)
    groups = [
        np.flatnonzero((cell == c) & (ids % 8 == k)) for c in range(4) for k in range(8)
    ]
    assert all(len(g) == 4 for g in groups)
    blocks = [rng.choice(g, size=(10000, 4)) for g in groups]
    idx = [
        np.concatenate(
            [draw for g, draw in zip(groups, blocks, strict=True) if qty[g[0]] == n],
            axis=1,
        )
        for n in (5, 6)
    ]
    draws = {"all": np.concatenate(idx, axis=1), "five": idx[0], "six": idx[1]}
    output = {}
    for s in (0, 1):
        scores = {}
        baselines = None
        for arm in ARMS:
            with np.load(root / "results" / f"plain{s}-{arm}.npz") as z:
                assert np.array_equal(z["ids"], ids)
                x = z["scores"]
            assert x.shape == (128, 2, 4, 9) and (x >= 0).all()
            if baselines is None:
                baselines = x[:, :, 2:].copy()
            else:
                assert np.array_equal(x[:, :, 2:], baselines)
            if arm == "static":
                assert np.array_equal(x[:, :, 0], x[:, :, 1])
            ti, tu, fi, fu, n, p, m, j, lost = np.moveaxis(x, -1, 0)
            assert (n == qty[:, None, None]).all() and (
                (ti <= tu) & (fi <= fu) & (m <= np.minimum(p, n))
            ).all()
            iou = ti / tu
            foil = fi / fu
            select = iou > foil
            methods = {}
            for k, name in enumerate(METHODS):
                success = (iou[:, :, k] > 0.5) & select[:, :, k]
                exact = p[:, :, k] == n[:, :, k]
                correct = exact & (m[:, :, k] == n[:, :, k])
                methods[name] = dict(
                    identity=success.all(1).astype(float),
                    one_history=success.mean(1),
                    target_iou=iou[:, :, k].mean(1),
                    foil_iou=foil[:, :, k].mean(1),
                    every_mask=correct.mean(1),
                    both_endings_correct=correct.all(1).astype(float),
                    exact=exact.mean(1),
                    joined=j[:, :, k].mean(1),
                )
            scores[arm] = methods
        out = {}
        for panel, d in draws.items():
            subset = (
                np.arange(128)
                if panel == "all"
                else np.flatnonzero(qty == (5 if panel == "five" else 6))
            )
            loc = np.searchsorted(subset, d)

            def stat(x):
                return describe(x[subset], loc)

            out[panel] = dict(
                systems={
                    a: {
                        k: {metric: stat(vec) for metric, vec in t.items()}
                        for k, t in table.items()
                    }
                    for a, table in scores.items()
                }
            )
            hist = scores["history"]
            learn = hist["learned"]
            out[panel]["contrasts"] = {
                name: stat(learn[metric] - alt[metric])
                for name, metric, alt in (
                    ("identity_minus_static", "identity", scores["static"]["learned"]),
                    ("identity_minus_repeat", "identity", hist["repeat"]),
                    ("identity_minus_random", "identity", scores["random"]["learned"]),
                    ("mask_gain_over_still", "every_mask", hist["still"]),
                    ("mask_gain_over_difference", "every_mask", hist["difference"]),
                )
            }
        full = out["all"]
        gain = full["contrasts"]["identity_minus_static"]
        mask = full["contrasts"]["mask_gain_over_still"]
        practical = full["contrasts"]["mask_gain_over_difference"]
        assert (
            full["systems"]["static"]["learned"]["identity"][0] == 0
            and full["systems"]["history"]["repeat"]["identity"][0] == 0
        )
        output[s] = dict(
            panels=out,
            identity_pass=full["systems"]["history"]["learned"]["identity"][1] > 0.75
            and gain[0] >= 0.1
            and gain[1] > 0,
            mask_effect_pass=mask[0] >= 0.1 and mask[1] > 0,
            replacement_pass=practical[1] > -0.05,
        )
        print(
            s,
            full["systems"]["history"]["learned"]["identity"],
            gain,
            mask,
            practical,
            flush=True,
        )
    (root / "summary.json").write_text(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    analyze(**vars(p.parse_args()))
