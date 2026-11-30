"""Track answers against true quantity when original stock identity points the other way."""

import argparse, json
from pathlib import Path
import numpy as np
from inventory_static.model import read
from motion_grouping.analyze import describe
from set_comparison.analyze import METHODS


def analyze(root):
    ids = [
        np.array(
            [
                r["seed"]
                for m in sorted((root / "test" / k).glob("cell-*/manifest.json"))
                for r in read(m)["rows"]
            ]
        )
        for k in ("dominant", "dispersed")
    ]
    assert all(len(np.unique(v)) == len(v) == 128 for v in ids)
    rng = np.random.default_rng(222713)
    draw = np.concatenate(
        [rng.integers(c * 32, (c + 1) * 32, (10000, 32)) for c in range(4)], 1
    )
    out = {}
    for s in (0, 1):
        reports = {}
        balanced = {}
        with np.load(root / "results" / f"plain{s}.npz") as z:
            assert np.array_equal(z["left_ids"], ids[0]) and np.array_equal(
                z["right_ids"], ids[1]
            )
            for name in (*METHODS, "oracle"):
                v = z[name]
                assert v.shape == (128, 2, 3, 3, 5, 2) and np.isfinite(v).all()
                same = []
                cross = {}
                parts = []
                ties = []
                for a in range(3):
                    h = (v[:, :, a, a] * np.array([1, -1]) > 0) + 0.5 * (
                        v[:, :, a, a] == 0
                    )
                    same.append(
                        dict(
                            balanced=describe(h.mean((1, 2, 3)), draw),
                            per_class=[
                                describe(h[..., i].mean((1, 2)), draw) for i in (0, 1)
                            ],
                        )
                    )
                    for b in (a - 1, a + 1):
                        if b < 0 or b > 2:
                            continue
                        role = int(b > a)
                        truth = 3 + a + role
                        bank_role = truth - (3 + b)
                        assert bank_role == 1 - role
                        m = v[:, :, a, b, :, role] * (1 - 2 * bank_role)
                        hit = (m > 0) + 0.5 * (m == 0)
                        per = hit.mean(2)
                        cross[f"{truth}_query{a}_bank{b}"] = [
                            describe(per[:, i], draw) for i in (0, 1)
                        ]
                        parts.append(per.mean(1))
                        ties.append((m == 0).mean((1, 2)))
                balanced[name] = np.mean(parts, 0)
                reports[name] = dict(
                    same=same,
                    cross=cross,
                    balanced=describe(balanced[name], draw),
                    ties=describe(np.mean(ties, 0), draw),
                    absolute_pass=min(v[1] for comp in cross.values() for v in comp)
                    > 0.75,
                )
            assert reports["oracle"]["balanced"] == [1.0, 1.0, 1.0] and all(
                r["balanced"] == [1.0, 1.0, 1.0] for r in reports["oracle"]["same"]
            )
        diff = {
            k: describe(balanced["sum"] - balanced[k], draw)
            for k in ("initial_sum", "shuffled", "tally", "mean")
        }
        out[s] = dict(
            methods=reports,
            effects=diff,
            training_pass=all(
                diff[k][0] >= 0.05 and diff[k][1] > 0
                for k in ("initial_sum", "shuffled")
            ),
        )
        print(
            s,
            {
                k: (reports[k]["balanced"], reports[k]["absolute_pass"])
                for k in ("sum", "mean", "tally", "initial_sum", "shuffled")
            },
            out[s]["training_pass"],
            flush=True,
        )
    (root / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    analyze(**vars(p.parse_args()))
