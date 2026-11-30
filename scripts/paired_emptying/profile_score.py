"""Score uneven sizes and elongation against matched or ordinary reference profiles."""

import argparse, json
from pathlib import Path
import numpy as np
from motion_grouping.analyze import describe
from paired_emptying.shape_score import extract, decisions

VIEWS = ("ordinary", "uneven", "long", "uneven_long")


def summarize(root):
    rng = np.random.default_rng(332571)
    draws = np.concatenate(
        [rng.integers(i * 8, (i + 1) * 8, (10000, 8)) for i in range(4)], axis=1
    )
    stat = lambda v: describe(v, draws)
    res = {}
    for s in (0, 1):
        files = [np.load(root / "features" / f"{s}-{c}.npz") for c in range(4)]
        counts = np.concatenate([v["counts"] for v in files]).reshape(32, 6, 2, 4, 2)
        correct = (
            (counts == np.array([5, 6])[None, None, :, None, None]).all(-1).mean(1)
        )
        detected = {
            str(i + 5): {k: stat(correct[:, i, j]) for j, k in enumerate(VIEWS)}
            for i in (0, 1)
        }
        sources = {
            k: np.concatenate([v[k] for v in files]).reshape(32, 6, 2, 4, 32)
            for k in ("paired_detector", "paired_reference", "frozen_detector")
        }
        cue = np.concatenate([v["visible"] for v in files]).reshape(32, 6, 2, 4, 2)
        sources.update(
            tally=counts[..., 0:1], area=cue[..., 0:1], perimeter=cue[..., 1:2]
        )
        result = {}
        for k, a in sources.items():
            test = {}
            for tag in ("fixed", "matched"):
                scores = {
                    name: decisions(a, 0, j, 0 if tag == "fixed" else j)
                    for j, name in enumerate(VIEWS)
                }
                t = {
                    name: {
                        m: stat(g[:, h]) for h, m in enumerate(("five", "six", "joint"))
                    }
                    for name, g in scores.items()
                }
                for name, g in scores.items():
                    t[name]["change"] = stat(g[:, 2] - scores["ordinary"][:, 2])
                t["interaction"] = stat(
                    scores["uneven_long"][:, 2]
                    - scores["long"][:, 2]
                    - scores["uneven"][:, 2]
                    + scores["ordinary"][:, 2]
                )
                test[tag] = t
            result[k] = test
        for v in files:
            v.close()
        res[s] = dict(detection=detected, methods=result)
        print(
            s,
            [
                (k, round(v["joint"][0], 3), round(v["change"][0], 3))
                for k, v in result["paired_detector"]["fixed"].items()
                if k != "interaction"
            ],
            flush=True,
        )
    (root / "summary.json").write_text(
        json.dumps(res, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.seed is None:
        summarize(a.root)
    else:
        extract(a.root, a.seed, a.cell, (5, 6))
