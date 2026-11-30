"""Test the prespecified paired detector and motion-yield criteria on fresh thin starts."""

import argparse, json
from pathlib import Path
import numpy as np
from inventory_static.model import read
from motion_grouping.analyze import describe


def run(root):
    files = sorted(root.glob("cell-*/manifest.json"))
    groups = [read(f)["rows"] for f in files]
    assert len(files) == 4 and all(len(g) == 32 for g in groups)
    for g in groups:
        for n in range(2, 6):
            for near in (False, True):
                assert sum(r["near"] == near and r["count"] == n for r in g) == 4
    rows = sum(groups, [])
    assert len({r["seed"] for r in rows}) == 128
    path = np.array(["motion" in r for r in rows])
    rng = np.random.default_rng(283903)
    draws = np.concatenate(
        [rng.integers(c * 32, c * 32 + 32, (10000, 32)) for c in range(4)], axis=1
    )
    result = dict(
        layouts=len(rows),
        paths=int(path.sum()),
        paths_by_count_and_spacing={
            str((n, spacing)): sum(
                "motion" in r and r["count"] == n and r["near"] == spacing for r in rows
            )
            for n in range(2, 6)
            for spacing in (False, True)
        },
        seeds={},
    )
    for seed, out in read(root / "score.json")["seeds"].items():
        assert all(a["seed"] == b["seed"] for a, b in zip(rows, out, strict=True))
        small = np.array([r["small"] for r in out])
        large = np.array([r["large"] for r in out])
        gain = describe(large - small, draws)
        passed = bool(
            large.mean() >= 0.9
            and gain[0] >= 0.1
            and gain[1] > 0
            and path.mean() >= 0.4
        )
        result["seeds"][seed] = dict(
            large=describe(large, draws),
            small=describe(small, draws),
            paired_loss=gain,
            path_large=int(large[path].sum()),
            path_small=int(small[path].sum()),
            qualified=passed,
        )
    print(json.dumps(result), flush=True)
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
