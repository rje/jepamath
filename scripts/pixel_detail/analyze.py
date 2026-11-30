"""Layout-paired native-minus-coarse and native-minus-parent comparisons."""

import argparse, json
from pathlib import Path
import numpy as np
from inventory_static.model import read
from motion_grouping.analyze import describe


def run(root):
    rows = [
        v
        for f in sorted((root / "heldout-six").glob("cell-*/manifest.json"))
        for v in read(f)["rows"]
    ]
    assert len(rows) == 128
    near = np.array([v["near"] for v in rows])
    ids = [r["seed"] for r in rows]
    rng = np.random.default_rng(286635)
    draws = np.concatenate(
        [rng.integers(c * 32, c * 32 + 32, (10000, 32)) for c in range(4)], axis=1
    )
    report = {}
    for seed in (0, 1):
        metrics = {}
        with np.load(root / "results" / f"plain{seed}.npz") as z:
            assert np.array_equal(z["ids"], ids)
            arrays = {k: z[k] for k in ("parent", "coarse", "native")}
            assert all(a.shape == (128, 2, 3) for a in arrays.values())
            for i, size in enumerate(("large", "thin")):
                metrics[size] = {}
                for j, measure in enumerate(("focal", "complete", "tally")):
                    vals = {k: v[:, i, j].astype(float) for k, v in arrays.items()}
                    comparisons = {k: describe(v, draws) for k, v in vals.items()}
                    for baseline in ("coarse", "parent"):
                        comparisons["gain_over_" + baseline] = describe(
                            vals["native"] - vals[baseline], draws
                        )
                    comparisons["spacing"] = {
                        k: {a: float(x[mask].mean()) for a, x in vals.items()}
                        for k, mask in [("near", near), ("far", ~near)]
                    }
                    metrics[size][measure] = comparisons
        v = metrics["thin"]["focal"]
        g = v["gain_over_coarse"]
        primary = g[0] >= 0.10 and g[1] > 0
        retained = all(
            metrics["large"][k]["gain_over_parent"][1] >= -0.05
            for k in ("focal", "complete")
        )
        report[seed] = dict(
            metrics=metrics,
            primary=primary,
            retained=retained,
            adopt=primary and retained and v["gain_over_parent"][1] > 0,
        )
        print(
            seed,
            "native minus coarse",
            g,
            "native minus parent",
            v["gain_over_parent"],
            "retention",
            retained,
            flush=True,
        )
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
