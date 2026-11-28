"""Summarize paired forecast distances and the prespecified checkpoint change by layout."""

import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
from jepatrain.placement_eval import intervals


def wins(x):
    return (np.sign(x) + 1) / 2


def metrics(d):
    margin = d[:, :, 0] - d[:, :, 1]
    ret, add = margin.T
    return dict(
        incoming=wins(add),
        correct_return=wins(-ret),
        balanced=(wins(add) + wins(-ret)) / 2,
        both=(add > 0) & (ret < 0),
        order=wins(add - ret),
        separation=add - ret,
        mean_preference=(add + ret) / 2,
        return_margin=ret,
        incoming_margin=add,
    )


def summarize(manifest_path, results):
    stamp = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    meta = json.loads(manifest_path.read_text())["rows"]
    assert json.loads((results / "complete.json").read_text()) == {
        "stamp": stamp,
        "rows": 128,
    }
    out, change = {}, {}
    for arm in ("plain0", "plain1"):
        rows = []
        for i in range(0, 128, 16):
            b = json.loads((results / f"{arm}-{i:03}.json").read_text())
            assert b["stamp"] == stamp and len(b["rows"]) == 16
            rows += b["rows"]
        assert [r["seed"] for r in rows] == [m["seed"] for m in meta]
        for light in ("lit", "unshadowed"):
            stages = {}
            for checkpoint in ("untouched", "5000", "30000", "100000"):
                stages[checkpoint] = {}
                for mode in ("visible", "movie", "still"):
                    d = np.array([r[light][checkpoint][mode] for r in rows])
                    assert d.shape == (128, 2, 2) and np.isfinite(d).all()
                    vals = metrics(d)
                    if mode == "still":
                        assert (
                            np.array_equal(d[:, 0], d[:, 1])
                            and (vals["balanced"] == 0.5).all()
                        )
                    stages[checkpoint][mode] = vals
                    out[f"{arm}/{light}/{checkpoint}/{mode}"] = {
                        k: intervals(v) for k, v in vals.items()
                    }
            change[f"{arm}/{light}"] = {
                k: intervals(
                    stages["100000"]["movie"][k].astype(float) - v.astype(float)
                )
                for k, v in stages["5000"]["movie"].items()
            }
    return dict(by_condition=out, change_5000_to_100000=change)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("results", type=Path)
    a = p.parse_args()
    print(json.dumps(summarize(a.manifest, a.results), allow_nan=False, indent=1))
