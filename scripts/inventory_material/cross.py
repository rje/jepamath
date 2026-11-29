"""Check competing geometry matches between independently generated geometry families."""

import argparse
import json
from pathlib import Path
import numpy as np
from inventory_material.residual import NAMES, features


def cue_arrays(root):
    result = []
    ids = []
    for f in sorted(root.glob("cell-*/manifest.json")):
        rows = json.loads(f.read_text())["rows"]
        for r in rows:
            with np.load(f.parent / f"{r['seed']}.npz") as z:
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                mask = (
                    np.abs(z["frames"].astype(np.int16) - z["empty"]).max(-1) > 10
                ) & keep
                result.append([[features(im) for im in grp] for grp in mask])
            ids.append(r["seed"])
    return np.array(ids), np.array(result)


def run(left, right, out):
    ia, a = cue_arrays(left)
    ib, b = cue_arrays(right)
    assert len(a) == len(b) > 0 and not (set(ia) & set(ib))
    assert np.array_equal(ia // 10000 % 100, ib // 10000 % 100)
    hits = []
    for query, bank in [(a, b), (b, a)]:
        d = np.abs(query[:, :, :, None, None, :] - bank[:, None, None, :, :, :]).mean(3)
        m = (d[:, :, :, 1] - d[:, :, :, 0]) * np.array([1, -1])[None, None, :, None]
        hits.append((m > 0) + 0.5 * (m == 0))
    arr = np.stack(hits, axis=1)
    report = {}
    for j, name in enumerate(NAMES):
        h = arr[..., j]
        report[name] = dict(
            dominant_to_dispersed=h[:, 0].mean((0, 1)).tolist(),
            dispersed_to_dominant=h[:, 1].mean((0, 1)).tolist(),
            opposed_queries=(h == 0).sum((0, 1, 2)).tolist(),
            opposed_layouts=(h == 0).any(axis=(1, 2)).sum(0).tolist(),
        )
    v = dict(layout_pairs=len(a), metrics=report)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cross-cues.json").write_text(json.dumps(v, indent=2))
    np.savez_compressed(out / "cross-cues.npz", left=ia, right=ib, hits=arr)
    print(v)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("left", "right", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
