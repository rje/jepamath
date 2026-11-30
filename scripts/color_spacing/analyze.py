"""Summarize frozen detectors with paired layout resampling in each material and cell."""

import argparse, json
from pathlib import Path
import numpy as np
from motion_grouping.analyze import describe
from inventory_static.model import read
from palette_transfer.render import NAMES


def analyze(root):
    lock = read(Path(__file__).with_name("lock.json"))
    ids = np.array(
        [
            r["seed"]
            for m in sorted((root / "test").glob("cell-*/manifest.json"))
            for r in read(m)["rows"]
        ]
    )
    assert len(ids) == len(np.unique(ids)) == 128
    rng = np.random.default_rng(211729)
    cell = (ids - 211000000) // 10000
    groups = [
        np.flatnonzero((cell == c) & (ids % 4 == p)) for c in range(4) for p in range(4)
    ]
    assert all(len(g) == 8 for g in groups)
    draws = np.concatenate(
        [rng.choice(g, size=(10000, 8), replace=True) for g in groups], axis=1
    )
    out = {"candidate": lock["candidate"]}
    for s in (0, 1):
        report = {}
        for arm in ("fixed", "varied", "random"):
            with np.load(root / "results" / f"plain{s}-{arm}.npz") as raw:
                assert np.array_equal(raw["ids"], ids)
                x = raw["scores"]
            assert x.shape == (128, 2, 4, 4, 2, 6)
            n, p, m, j, miss, extras = np.moveaxis(x, -1, 0)
            assert (n == np.array([5, 5, 6, 6])[None, None, None, :, None]).all()
            assert (
                (m <= np.minimum(n, p)).all()
                and (miss <= n).all()
                and (extras <= p).all()
            )
            ok = ((n == p) & (m == n)).astype(float)
            for c, cam in enumerate(("RGB", "gray")):
                for split, mode in enumerate(("raw", "split")):
                    name = f"{arm}_{cam}_{mode}"
                    panels = {}
                    for pal, label in enumerate(NAMES):
                        for k, cond in enumerate(
                            ("five_wide", "five_close", "six_wide", "six_close")
                        ):
                            ix = (slice(None), c, pal, k, split)
                            panels[f"{label}_{cond}"] = {
                                metric: describe(val, draws)
                                for metric, val in (
                                    ("every", ok[ix]),
                                    ("exact", n[ix] == p[ix]),
                                    ("joined", j[ix]),
                                    ("missing_foreground", miss[ix] > 0),
                                    ("background_only", extras[ix] > 0),
                                )
                            }
                    primary = ok[:, c, 3, 3, split]
                    report[name] = dict(
                        panels=panels,
                        narrow_minus_wide=describe(
                            primary - ok[:, c, 3, 2, split], draws
                        ),
                        changed_minus_original=describe(
                            primary - ok[:, c, 0, 3, split], draws
                        ),
                        split_gain=describe(
                            ok[:, c, 3, 3, 1] - ok[:, c, 3, 3, 0], draws
                        ),
                        # These are non-exclusive diagnoses among all scenes.
                        failed_and_joined=describe(
                            (primary == 0) & (j[:, c, 3, 3, split] > 0), draws
                        ),
                        failed_and_missing=describe(
                            (primary == 0) & (miss[:, c, 3, 3, split] > 0), draws
                        ),
                    )
        primary = report[lock["candidate"]]["panels"]
        passed = all(
            primary["both_six_" + cond]["every"][1] > 0.75 for cond in ("wide", "close")
        )
        out[s] = dict(systems=report, passed=passed)
        print(
            s,
            lock["candidate"],
            {c: primary["both_six_" + c]["every"] for c in ("wide", "close")},
            passed,
            flush=True,
        )
    (root / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    analyze(**vars(p.parse_args()))
