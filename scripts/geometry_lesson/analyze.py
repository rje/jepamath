"""Paired architecture-preserving training-data comparison, resampling complete layouts."""

import argparse
import json
from pathlib import Path

import numpy as np
from instance_discovery.analyze import panel
from motion_grouping.analyze import describe


def analyze(root):
    seeds = {}
    for s in (0, 1):
        arms = {}
        for arm in ("ordinary", "broader"):
            with np.load(root / "results" / f"plain{s}-{arm}.npz") as data:
                arms[arm] = {}
                for k in ("box", "cylinder", "dominant", "dispersed"):
                    ids = [
                        r["seed"]
                        for f in sorted((root / k).glob("cell-*/manifest.json"))
                        for r in json.loads(f.read_text())["rows"]
                    ]
                    assert len(set(ids)) == 128 and np.array_equal(
                        ids, data[k + "_seeds"]
                    )
                    a = data[k]
                    q, pred, hits, masks, cc, cc_masks = np.moveaxis(a, -1, 0)
                    levels = list(range(7)) if k in ("box", "cylinder") else [3, 4] * 5
                    assert (q == levels).all() and (a >= 0).all()
                    assert (
                        (hits <= np.minimum(pred, q)).all()
                        and (masks <= np.minimum(q, pred)).all()
                        and (cc_masks <= np.minimum(q, cc)).all()
                    )
                    arms[arm][k] = a
                arms[arm]["material"] = np.concatenate(
                    [arms[arm][v] for v in ("dominant", "dispersed")], axis=1
                )
        scores = {}
        for k in ("box", "cylinder", "material", "dominant", "dispersed"):
            draws = np.random.default_rng(158792).integers(128, size=(10000, 128))
            deltas = {}
            for arm in arms:
                x = arms[arm][k]
                scores.setdefault(k, {})[arm] = panel(x, draws)
                q, p, h, m, cc, ccm = np.moveaxis(x, -1, 0)
                for key, val in dict(
                    exact_tally=(p == q).mean(1),
                    localization_f1=(2 * h.sum(1)) / (p + q).sum(1),
                    instance_f1=(2 * m.sum(1)) / (p + q).sum(1),
                    foreground_exact=(cc == q).mean(1),
                ).items():
                    deltas[key] = (
                        deltas.get(key, 0) + (1 if arm == "broader" else -1) * val
                    )
            scores[k]["gain"] = {
                key: describe(value, draws) for key, value in deltas.items()
            }
        effect = scores["material"]["gain"]["exact_tally"]
        passed = (
            effect[0] >= 0.10
            and effect[1] > 0
            and all(
                scores[k]["gain"]["exact_tally"][1] > -0.05 for k in ("box", "cylinder")
            )
        )
        scores["supplement_pass"] = bool(passed)
        scores["discovery_pass"] = all(
            scores[k]["broader"]["passed"] for k in ("material", "box", "cylinder")
        )
        print(
            s,
            scores["material"]["gain"],
            "supplement",
            passed,
            "detection",
            scores["discovery_pass"],
            flush=True,
        )
        seeds[str(s)] = scores
    (root / "summary.json").write_text(json.dumps(seeds, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    analyze(**vars(p.parse_args()))
