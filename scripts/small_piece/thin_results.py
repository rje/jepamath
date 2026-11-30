"""Report layout-paired treatment effects on future six-piece trays."""

import argparse, json
from pathlib import Path
import numpy as np
from inventory_static.model import read
from motion_grouping.analyze import describe


def run(root):
    cells = [
        read(root / "heldout-six" / f"cell-{c}" / "manifest.json")["rows"]
        for c in range(4)
    ]
    rows = sum(cells, [])
    assert len(rows) == 128 and all(len(g) == 32 for g in cells)
    near = np.array([r["near"] for r in rows])
    rng = np.random.default_rng(285679)
    draws = np.concatenate(
        [rng.integers(c * 32, c * 32 + 32, (10000, 32)) for c in range(4)], axis=1
    )
    out = {}
    for s in (0, 1):
        score = {}
        for arm in ("ordinary", "small"):
            with np.load(root / "results" / f"plain{s}-{arm}.npz") as z:
                assert np.array_equal(z["six_ids"], [r["seed"] for r in rows])
                score[arm] = z["six"]
                assert score[arm].shape == (128, 2, 3)
        diff = score["small"] - score["ordinary"]
        summary = {}
        for j, size in enumerate(("large", "thin")):
            summary[size] = {}
            for i, metric in enumerate(("focal", "complete", "exact_tally")):
                summary[size][metric] = {
                    arm: describe(z[:, j, i], draws) for arm, z in score.items()
                }
                summary[size][metric]["change"] = describe(diff[:, j, i], draws)
                summary[size][metric]["by_spacing"] = {
                    k: {a: float(v[t, j, i].mean()) for a, v in score.items()}
                    for k, t in [("near", near), ("far", ~near)]
                }
        gain = summary["thin"]["focal"]["change"]
        improved = gain[0] >= 0.10 and gain[1] > 0
        retained = all(
            summary["large"][k]["change"][1] >= -0.05 for k in ("focal", "complete")
        )
        out[s] = dict(
            scores=summary,
            primary_improved=improved,
            large_retained=retained,
            adoption=improved and retained,
        )
        print(s, "thin gain", gain, "large retention", retained, flush=True)
    (root / "summary.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
