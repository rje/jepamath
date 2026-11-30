"""Trace comparator changes on matched edits with verified query and reference partitions."""

import argparse, json
from pathlib import Path
import numpy as np
from quantity_material.analyze import outcomes
from motion_grouping.analyze import describe


def run(root):
    report = {}
    rng = np.random.default_rng(302761)
    draw = np.concatenate(
        [rng.integers(i * 16, (i + 1) * 16, (10000, 16)) for i in range(4)], axis=1
    )
    stat = lambda x: describe(x.reshape(64, -1).mean(1), draw)
    for s in (0, 1):
        with (
            np.load(root / f"edit-choices-{s}.npz") as z,
            np.load(
                root.parent / "mask-completion/count-transfer" / f"seed-{s}.npz"
            ) as old,
        ):
            assert np.array_equal(
                z["ids"].astype(str), old["ids"].astype(str)
            ) and np.array_equal(np.sign(z["frozen"]), np.sign(old["completion"]))
            m = old["completion_masks"]
            target = np.array([5, 5, 6] * 2 + [5, 6] * 5)
            correct = (m == target[None, :, None]).all(-1)
            query = correct[:, :6].reshape(128, 2, 3)[:, :, 1:].all(-1)
            bank = correct[np.arange(128) ^ 1, 6:].all(-1)
            groups = {
                "all": np.ones_like(query),
                "complete_queries": query,
                "all_queries_and_banks": query & bank[:, None],
                "incomplete_queries": ~query,
            }
            arm = {k: outcomes(z[k]) for k in ("frozen", "paired", "shuffled")}
            res = {}
            for k, mask in groups.items():
                res[k] = dict(
                    examples=int(mask.sum()),
                    reciprocal_blocks=int(mask.reshape(64, -1).any(1).sum()),
                    methods={
                        a: {
                            v: float(t[v][mask].mean()) if mask.any() else None
                            for v in ("both", "enlarged_five", "added_six")
                        }
                        for a, t in arm.items()
                    },
                )
            res["construction"] = [
                {k: stat(v["both"][:, j]) for k, v in arm.items()} for j in (0, 1)
            ]
            report[s] = res
    (root / "trace.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
