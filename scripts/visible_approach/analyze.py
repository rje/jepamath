"""Paired changes on identical ending frames, stratified by scene cell and quantity."""

import argparse, json
from pathlib import Path
import numpy as np
from inventory_static.model import read
from motion_grouping.analyze import describe
from visible_approach.score import METHODS


def analyze(root):
    ids = np.array(
        [
            r["seed"]
            for m in sorted((root / "test").glob("cell-*/manifest.json"))
            for r in read(m)["rows"]
        ]
    )
    assert len(ids) == len(np.unique(ids)) == 128
    cell = (ids - 213000000) // 10000
    qty = 5 + (ids // 4) % 2
    rng = np.random.default_rng(213791)
    groups = {
        (c, n): np.flatnonzero((cell == c) & (qty == n))
        for c in range(4)
        for n in (5, 6)
    }
    assert all(len(g) == 16 for g in groups.values())
    by_n = {
        n: np.concatenate(
            [rng.choice(groups[c, n], size=(10000, 16)) for c in range(4)], axis=1
        )
        for n in (5, 6)
    }
    panels = {
        "five": by_n[5],
        "six": by_n[6],
        "all": np.concatenate(tuple(by_n.values()), axis=1),
    }
    out = {}
    for s in (0, 1):
        with np.load(root / "results" / f"plain{s}.npz") as z:
            assert np.array_equal(ids, z["ids"])
            donors = z["donors"]
            assert (
                set(donors) == set(ids)
                and (donors != ids).all()
                and (donors % 8 == ids % 8).all()
                and ((donors - 213000000) // 10000 == cell).all()
            )
            x = z["scores"]
            assert x.shape == (128, 5, 5) and np.array_equal(x[:, 0], x[:, 1])
        n, p, m, j, missing = np.moveaxis(x, -1, 0)
        assert (
            (x >= 0).all()
            and (n == qty[:, None]).all()
            and (m <= np.minimum(n, p)).all()
            and (j <= 1).all()
            and (missing <= n).all()
        )
        ok = ((n == p) & (m == n)).astype(float)
        metrics = {}
        for panel, draws in panels.items():
            # describe computes the point mean on its input. Subset the vector for each count.
            subset = (
                np.arange(128)
                if panel == "all"
                else np.flatnonzero(qty == int(5 if panel == "five" else 6))
            )
            loc = np.searchsorted(subset, draws)

            def stat(values):
                return describe(values[subset], loc)

            metrics[panel] = dict(
                methods={
                    method: {
                        name: stat(arr[:, k])
                        for name, arr in (
                            ("every", ok),
                            ("exact", n == p),
                            ("joined", j),
                            ("missing", missing > 0),
                        )
                    }
                    for k, method in enumerate(METHODS)
                },
                gain=stat(ok[:, 2] - ok[:, 1]),
                versus_mismatch=stat(ok[:, 2] - ok[:, 3]),
                gain_over_start_masks=stat(ok[:, 2] - ok[:, 4]),
            )
        a = metrics["all"]
        out[s] = dict(
            panels=metrics,
            pass_effect=a["gain"][0] >= 0.1
            and a["gain"][1] > 0
            and a["versus_mismatch"][1] > 0,
        )
        print(
            s,
            out[s]["pass_effect"],
            a["methods"]["aligned"],
            a["gain"],
            a["versus_mismatch"],
            flush=True,
        )
    (root / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    analyze(**vars(p.parse_args()))
