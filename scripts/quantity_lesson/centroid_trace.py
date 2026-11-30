"""Remove bank dispersion from the decision rule using only the displayed bank embeddings."""

import argparse, json
from pathlib import Path
import numpy as np
from inventory_static.model import read
from quantity_lesson.analyze import summarize
from motion_grouping.analyze import describe


def compare_banks(query, bank):
    # Margins are positive for the bank with the smaller physical quantity.
    centroid = bank.mean(axis=1)
    sim = np.einsum("lihf,lcf->lihc", query, centroid)
    norm = np.sqrt((centroid**2).sum(-1))
    classic = sim[..., 0] - sim[..., 1]
    normalized = sim / norm[:, None, None, :].clip(1e-12)
    return dict(
        original=classic,
        centroid=classic + (norm[:, 1] ** 2 - norm[:, 0] ** 2)[:, None, None] / 2,
        normalized=normalized[..., 0] - normalized[..., 1],
    )


def run(root, out):
    rng = np.random.default_rng(236071)
    draw = np.concatenate(
        [rng.integers(32 * c, 32 * (c + 1), (10000, 32)) for c in range(4)], 1
    )
    result = {}
    for panel, offsets in (("primary", (0, 1, 2)), ("six", (2, 3))):
        result[panel] = {}
        for s in (0, 1):
            with np.load(root / "scores" / f"{panel}-{s}.npz") as z:
                scores = {}
                changed = 0
                total = 0
                x, y = [
                    z[f"varied_detected_{k}_embedding"].astype(np.float64)
                    for k in ("left", "right")
                ]
                for ia, a in enumerate(offsets):
                    for ib, b in enumerate(offsets):
                        if abs(a - b) > 1:
                            continue
                        lf = compare_banks(x[:, ia], y[:, ib])
                        rt = compare_banks(y[:, ia], x[:, ib])
                        suffix = f"_{a}_{b}"
                        for key in lf:
                            scores[key + suffix] = np.stack((lf[key], rt[key]), 1)
                        old = z["varied_detected" + suffix]
                        v = scores["original" + suffix]
                        assert np.max(np.abs(v - old)) < 3e-6
                        changed += int((np.sign(v) != np.sign(old)).sum())
                        total += v.size
                per = {}
                summary = {}
                for method in ("original", "centroid", "normalized"):
                    per[method], summary[method] = summarize(
                        scores, offsets, draw, method
                    )
                gain = {
                    k: describe(v["cross"] - per["original"]["cross"], draw)
                    for k, v in per.items()
                    if k != "original"
                }
                result[panel][s] = dict(
                    systems=summary,
                    pairwise_gain=gain,
                    float64_changed=changed,
                    total_choices=total,
                )
                print(
                    panel,
                    s,
                    {k: summary[k]["measures"]["cross"][0] for k in summary},
                    gain,
                    flush=True,
                )
    out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
