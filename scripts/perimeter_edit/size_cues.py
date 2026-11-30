"""Audit the smallest and largest visible piece without using the trained model."""

import argparse, json
from pathlib import Path
import numpy as np
from inventory_static.model import read
from palette_transfer.components import masks
from quantity_material.analyze import outcomes
from motion_grouping.analyze import describe


def run(data, output):
    rows = sorted(read(data / "rows.json"))
    assert len(rows) == 128 and all(
        rows[i][:2] == rows[i ^ 1][:2] and rows[i][2] != rows[i ^ 1][2]
        for i in range(128)
    )
    features = []
    added = []
    for *_, sid in rows:
        with np.load(data / f"{sid}.npz") as z:
            frames = np.concatenate(
                [z[k].reshape(-1, 128, 128, 3) for k in ("query", "bank")]
            )
            keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
            fg = (abs(frames.astype(np.int16) - z["empty"]).max(-1) > 10) & keep
            values = []
            for m in fg:
                pieces = masks(m, False)
                areas = pieces.sum((1, 2))
                values.append([int(areas.min()), int(areas.max())])
            features.append(values)
            added.extend([int((fg[j + 2] & ~fg[j]).sum()) for j in (0, 3)])
    vals = np.array(features)
    rng = np.random.default_rng(267411)
    draws = np.concatenate(
        [rng.integers(c * 16, c * 16 + 16, (10000, 16)) for c in range(4)], axis=1
    )
    out = dict(
        added_area=np.percentile(added, [0, 25, 50, 75, 100]).tolist(),
        added_below_30=int((np.array(added) < 30).sum()),
        cues={},
    )
    for k, name in enumerate(("smallest", "largest")):
        q = vals[:, :6, k].reshape(128, 2, 3)
        b = vals[np.arange(128) ^ 1, 6:, k].reshape(128, 5, 2)
        dist = np.abs(q[..., None, None] - b[:, None, None]).mean(-2)
        result = outcomes(dist[..., 1] - dist[..., 0])
        out["cues"][name] = {
            key: describe(v.reshape(64, -1).mean(1), draws) for key, v in result.items()
        }
        delta = q[:, :, 2] - q[:, :, 1]
        out["cues"][name]["smaller_in_added"] = [
            int((delta < 0).sum()),
            int((delta == 0).sum()),
            int((delta > 0).sum()),
        ]
    output.write_text(json.dumps(out, indent=2) + "\n")
    print(
        out["added_area"],
        out["added_below_30"],
        [(k, v["both"], v["smaller_in_added"]) for k, v in out["cues"].items()],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
