"""Estimate the teaching effect and retention on paired approaches at two spans."""

import argparse, json
from pathlib import Path
import numpy as np
from motion_grouping.analyze import describe
from inventory_static.model import read


def analyze(root, base=220000000):
    ids = np.array(
        [
            v["seed"]
            for m in sorted((root / "test").glob("cell-*/manifest.json"))
            for v in read(m)["rows"]
        ]
    )
    assert len(np.unique(ids)) == len(ids) == 128
    rng = np.random.default_rng(220749)
    q = 5 + ids // 4 % 2
    groups = [
        np.flatnonzero(((ids - base) // 10000 == c) & (ids % 8 == k))
        for c in range(4)
        for k in range(8)
    ]
    assert all(len(g) == 4 for g in groups)
    blocks = [rng.choice(g, size=(10000, 4)) for g in groups]
    out = {}
    for s in (0, 1):
        data = {}
        base = None
        for arm in ("standard", "mixed"):
            with np.load(root / "results" / f"plain{s}-{arm}.npz") as z:
                assert np.array_equal(z["ids"], ids)
                x = z["scores"]
            assert x.shape == (128, 2, 2, 5, 9) and np.array_equal(
                x[:, 0, :, 1:4], x[:, 1, :, 1:4]
            )
            if base is None:
                base = x[:, :, :, 2:].copy()
            else:
                assert np.array_equal(x[:, :, :, 2:], base)
            ti, tu, fi, fu, n, p, m, j, missing = np.moveaxis(x, -1, 0)
            assert (
                (n == q[:, None, None, None]).all()
                and (m <= np.minimum(n, p)).all()
                and (ti <= tu).all()
                and (fi <= fu).all()
            )
            ok = (p == n) & (m == n)
            iou = ti / tu
            data[arm] = dict(
                identity=((iou > 0.5) & (iou > fi / fu)).all(2).astype(float),
                every=ok.mean(2),
                both=ok.all(2).astype(float),
                overlap=iou.mean(2),
                joined=j.mean(2),
            )
        panels = {}
        for label, nobj in [("all", None), ("five", 5), ("six", 6)]:
            ix = np.arange(128) if nobj is None else np.flatnonzero(q == nobj)
            draw = np.concatenate(
                [
                    b
                    for b, g in zip(blocks, groups, strict=True)
                    if nobj is None or q[g[0]] == nobj
                ],
                axis=1,
            )
            loc = np.searchsorted(ix, draw)

            def stat(v):
                return describe(v[ix], loc)

            spans = {}
            for i, span in enumerate(("normal", "quarter")):
                row = {}
                for arm, metrics in data.items():
                    row[arm] = {k: stat(val[:, i, 0]) for k, val in metrics.items()}
                for k in ("identity", "every"):
                    row[k + "_gain"] = stat(
                        data["mixed"][k][:, i, 0] - data["standard"][k][:, i, 0]
                    )
                for k, idx in [
                    ("still", 3),
                    ("long_difference", 2),
                    ("short_difference", 4),
                ]:
                    row[k] = stat(data["mixed"]["every"][:, i, idx])
                    row["versus_" + k] = stat(
                        data["mixed"]["every"][:, i, 0]
                        - data["mixed"]["every"][:, i, idx]
                    )
                spans[span] = row
            panels[label] = spans
        a = panels["all"]
        kinds = ("identity_gain", "every_gain")
        out[s] = dict(
            panels=panels,
            primary_pass=all(
                a["quarter"][k][0] >= 0.1 and a["quarter"][k][1] > 0 for k in kinds
            ),
            retention_pass=all(a["normal"][k][1] > -0.05 for k in kinds),
            absolute_pass=a["quarter"]["mixed"]["identity"][1] > 0.75
            and all(
                panels[k]["quarter"]["mixed"]["every"][1] > 0.75
                for k in ("five", "six")
            ),
        )
        print(
            s, {k: a["quarter"][k] for k in ("standard", "mixed", *kinds)}, flush=True
        )
    (root / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--base", type=int, default=220000000)
    analyze(**vars(p.parse_args()))
