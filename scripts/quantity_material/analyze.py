"""Resample reciprocal query and bank layouts as a single block within camera cell."""

import argparse, json
from pathlib import Path
import numpy as np
from inventory_static.model import read
from motion_grouping.analyze import describe


def outcomes(v):
    assert v.shape == (128, 2, 3) and np.isfinite(v).all()
    base, grown, added = np.moveaxis(v, -1, 0)
    hit = lambda x: (x > 0) + 0.5 * (x == 0)
    return dict(
        order=hit(grown - added),
        original_five=hit(base),
        enlarged_five=hit(grown),
        added_six=hit(-added),
        both=hit(grown) * hit(-added),
        both_strict=(grown > 0) & (added < 0),
        ties=(grown == added),
    )


def run(root, perimeter=False):
    rng = np.random.default_rng(231021)
    draw = np.concatenate(
        [rng.integers(16 * c, 16 * (c + 1), (10000, 16)) for c in range(4)], axis=1
    )
    groups = sorted(
        (c, r, v["family"], v["seed"])
        for c in range(4)
        for fam in ("dominant", "dispersed")
        for r, v in enumerate(
            [
                v
                for v in read(
                    root
                    / ("qualified" if perimeter else "confirmation")
                    / f"cell-{c}"
                    / "manifest.json"
                )["rows"]
                if v["family"] == fam
            ]
        )
    )
    expected = [v[3] for v in groups]
    report = {}
    for s in (0, 1):
        with np.load(root / "results" / f"plain{s}.npz") as z:
            assert np.array_equal(z["ids"], expected)
            stats = {}
            values = {}
            for tag in sorted(set(z.files) - {"ids"}):
                panels = {}
                metrics = outcomes(z[tag])
                values[tag] = metrics
                for role in ("all", "original_three", "original_four"):
                    panels[role] = {}
                    for key, items in metrics.items():
                        v = (
                            items.mean(1)
                            if role == "all"
                            else items[:, int(role == "original_four")]
                        )
                        panels[role][key] = describe(v.reshape(64, 2).mean(1), draw)
                stats[tag] = panels
            assert stats["tally_reference"]["all"]["both"][0] == 1
            delta = (
                values["varied_detected"]["order"] - values["initial_detected"]["order"]
            )
            gain = describe(delta.reshape(64, -1).mean(1), draw)
            v = stats["varied_detected"]
            report[s] = dict(
                systems=stats,
                paired_training_gain=gain,
                directional_pass=v["all"]["order"][1] > 0.75,
                training_gain_pass=gain[1] > 0,
                categorical_pass=all(
                    v[g][k][1] > 0.75
                    for g in ("original_three", "original_four")
                    for k in ("enlarged_five", "added_six", "both")
                ),
            )
            assert np.array_equal(
                values["centroid_detected"]["order"], values["varied_detected"]["order"]
            )
            centroid_gain = (
                values["centroid_detected"]["both"] - values["varied_detected"]["both"]
            )
            report[s]["paired_centroid_gain"] = describe(
                centroid_gain.reshape(64, -1).mean(1), draw
            )
            print(
                s,
                {
                    k: v["all"][k]
                    for k in ("order", "enlarged_five", "added_six", "both")
                },
                "gain",
                gain,
                flush=True,
            )
    (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--perimeter", action="store_true")
    run(**vars(p.parse_args()))
