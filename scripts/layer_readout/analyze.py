"""Analyze exact tallies and one-to-one masks, keeping all variants of a layout together."""

import argparse, json
from pathlib import Path
import numpy as np
from motion_grouping.analyze import describe


def analyze(root):
    out = {}
    draws = np.random.default_rng(181031).integers(128, size=(10000, 128))
    for seed in (0, 1):
        results = {}
        values = {}
        for arm in ("final", "early"):
            with np.load(root / "results" / f"plain{seed}-{arm}.npz") as z:
                panels = {}
                for k in ("box", "cylinder", "dominant", "dispersed"):
                    ids = [
                        r["seed"]
                        for f in sorted((root / k).glob("cell-*/manifest.json"))
                        for r in json.loads(f.read_text())["rows"]
                    ]
                    assert len(set(ids)) == 128 and np.array_equal(z[k + "_ids"], ids)
                    counts = (
                        np.arange(7) if k in ("box", "cylinder") else np.tile([3, 4], 5)
                    )
                    x = z[k]
                    assert x.shape == (128, 2, len(counts), 5) and (x >= 0).all()
                    assert (
                        (x[..., 0] == counts).all()
                        and (x[..., 2] <= np.minimum(x[..., 0], x[..., 1])).all()
                        and (x[..., 3] <= x[..., 4]).all()
                    )
                    panels[k] = x
                panels["material"] = np.concatenate(
                    [panels["dominant"], panels["dispersed"]], axis=2
                )
            for k, x in panels.items():
                for j, cam in enumerate(("color", "gray")):
                    q, p, m, i, u = np.moveaxis(x[:, j], -1, 0)
                    per = dict(
                        exact=(p == q).mean(1),
                        every_mask=((p == q) & (m == q)).mean(1),
                        mask_f1=2 * m.sum(1) / (p + q).sum(1),
                        foreground_iou=i.sum(1) / u.sum(1),
                    )
                    entry = {name: describe(v, draws) for name, v in per.items()}
                    entry["classwise_exact"] = {
                        str(n): describe(
                            ((p == q) & (q == n)).sum(1) / (q == n).sum(1), draws
                        )
                        for n in np.unique(q)
                    }
                    results.setdefault(k, {}).setdefault(cam, {})[arm] = entry
                    values[arm, k, cam] = per["every_mask"]
        for k, cams in results.items():
            for cam, e in cams.items():
                e["gain"] = describe(
                    values["early", k, cam] - values["final", k, cam], draws
                )
        gain = results["material"]["color"]["gain"]
        results["primary_pass"] = gain[0] >= 0.1 and gain[1] > 0
        results["retention_pass"] = all(
            results[k][cam]["gain"][1] > -0.05
            for k, cam in (
                ("box", "color"),
                ("cylinder", "color"),
                ("material", "gray"),
            )
        )
        results["absolute"] = {
            arm: {
                cam: all(
                    results[k][cam][arm]["mask_f1"][1] > 0.8
                    and all(
                        v[1] > 0.75
                        for v in results[k][cam][arm]["classwise_exact"].values()
                    )
                    for k in ("box", "cylinder", "material")
                )
                for cam in ("color", "gray")
            }
            for arm in ("early", "final")
        }
        out[seed] = results
        print(
            seed,
            gain,
            results["primary_pass"],
            results["retention_pass"],
            results["absolute"],
        )
    (root / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    analyze(**vars(p.parse_args()))
