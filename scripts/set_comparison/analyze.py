"""Layout-paired exact-material banks, with tie credit and direction-specific bounds."""

import argparse, json
from pathlib import Path
import numpy as np
from inventory_static.model import read
from motion_grouping.analyze import describe

METHODS = ("initial_sum", "sum", "initial_mean", "mean", "shuffled", "tally")


def analyze(root):
    ids = [
        np.array(
            [
                r["seed"]
                for f in sorted((root / k).glob("cell-*/manifest.json"))
                for r in read(f)["rows"]
            ]
        )
        for k in ("dominant", "dispersed")
    ]
    assert all(len(np.unique(v)) == 128 for v in ids) and not set(ids[0]) & set(ids[1])
    rng = np.random.default_rng(219733)
    draws = np.concatenate(
        [rng.integers(c * 32, (c + 1) * 32, size=(10000, 32)) for c in range(4)], 1
    )
    out = {}
    for s in (0, 1):
        summary = {}
        balanced = {}
        with np.load(root / "results" / f"plain{s}.npz") as z:
            assert np.array_equal(ids[0], z["left_ids"]) and np.array_equal(
                ids[1], z["right_ids"]
            )
            for k in METHODS:
                margins = z[k]
                assert margins.shape == (128, 2, 5, 2) and np.isfinite(margins).all()
                hit = np.where(
                    margins == 0, 0.5, ((margins * np.array([1, -1])) > 0).astype(float)
                )
                v = hit.mean(2)
                flat = hit.mean((1, 2, 3))
                balanced[k] = flat
                entry = dict(
                    balanced=describe(flat, draws),
                    ties=describe((margins == 0).mean((1, 2, 3)), draws),
                    direction_classes=[
                        [describe(v[:, i, j], draws) for j in (0, 1)] for i in (0, 1)
                    ],
                )
                if k != "tally":
                    entry["fitting_pairs"] = z[k + "_fit"].tolist()
                summary[k] = entry
            counts = z["fit_counts"]
            assert counts.shape == (256, 8, 2)
            train_diag = dict(
                empty=float((counts == 0).mean()),
                correct_count=float(
                    (counts == (3 + np.arange(8) // 4)[None, :, None]).mean()
                ),
            )
            for key in ("left_counts", "right_counts"):
                assert z[key].shape == (128, 5, 2)
        effects = {
            k: describe(balanced["sum"] - balanced[k], draws)
            for k in ("initial_sum", "shuffled", "mean", "tally")
        }
        out[s] = dict(
            methods=summary,
            effects=effects,
            fit_detection=train_diag,
            absolute_pass=min(
                v[1] for d in summary["sum"]["direction_classes"] for v in d
            )
            > 0.75,
            training_pass=all(
                effects[k][0] >= 0.05 and effects[k][1] > 0
                for k in ("initial_sum", "shuffled")
            ),
        )
        print(
            s,
            "sum",
            summary["sum"]["balanced"],
            "initial",
            summary["initial_sum"]["balanced"],
            "shuffled",
            summary["shuffled"]["balanced"],
            "tally",
            summary["tally"]["balanced"],
            out[s]["absolute_pass"],
            out[s]["training_pass"],
            flush=True,
        )
    (root / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    analyze(**vars(p.parse_args()))
