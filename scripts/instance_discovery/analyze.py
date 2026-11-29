"""Summarize tally accuracy and mask matching over complete layouts."""

import argparse, json
from pathlib import Path
import numpy as np
from motion_grouping.analyze import describe


def panel(x, draws):
    # Each layout has the same number of images per quantity.
    truth, candidates, hits, matched, components, component_matches = np.moveaxis(
        x, -1, 0
    )
    assert np.all(
        (hits <= truth) & (matched <= hits + np.maximum(candidates - hits, 0))
    )
    sets = {}
    levels = sorted(np.unique(truth).tolist())
    for method, pred, tp in [
        ("centers", candidates, matched),
        ("components", components, component_matches),
    ]:
        out = {}
        for q in [None, *levels]:
            select = np.ones_like(truth, bool) if q is None else truth == q
            n = select.sum(1)
            assert len(set(n)) == 1 and n[0] > 0
            mean = lambda v: (v * select).sum(1) / n
            ref = (truth * select).sum(1)
            p = (pred * select).sum(1)
            m = (tp * select).sum(1)
            f1 = np.divide(
                2 * m, p + ref, out=np.ones(len(p), float), where=(p + ref) > 0
            )
            metrics = dict(
                exact=mean(pred == truth),
                mae=mean(abs(pred - truth)),
                false_positive_instances=(p - m) / n,
                misses=(ref - m) / n,
                instance_f1=f1,
                all_instances_correct=mean((tp == pred) & (tp == truth)),
            )
            if method == "centers":
                g = (hits * select).sum(1)
                metrics["localization_f1"] = np.divide(
                    2 * g, p + ref, out=np.ones(len(p), float), where=(p + ref) > 0
                )
            out["all" if q is None else str(q)] = {
                k: describe(v, draws) for k, v in metrics.items()
            }
        sets[method] = out
    sets["count_gain_over_components"] = describe(
        ((candidates == truth).astype(float) - (components == truth)).mean(1), draws
    )
    sets["passed"] = (
        all(sets["centers"][str(q)]["exact"][1] > 0.75 for q in levels)
        and sets["centers"]["all"]["instance_f1"][1] > 0.80
    )
    return sets


def run(root):
    res = {}
    for s in range(2):
        z = np.load(root / "results" / f"plain{s}.npz")
        for k in ("box", "cylinder", "dominant", "dispersed"):
            folder = (
                root / k
                if k in ("box", "cylinder")
                else root.parent
                / "material"
                / ("confirm-dom" if k == "dominant" else "confirm-dis")
            )
            ids = [
                r["seed"]
                for f in sorted(folder.glob("cell-*/manifest.json"))
                for r in json.loads(f.read_text())["rows"]
            ]
            assert np.array_equal(z[k + "_seeds"], ids) and len(set(ids)) == 128
            if k in ("box", "cylinder"):
                assert np.all(z[k][:, :, 0] == np.arange(7)[None])
            else:
                assert np.all(z[k][:, :, 0] == np.tile([3, 4], 5)[None])
            assert (
                (z[k] >= 0).all()
                and np.all(z[k][:, :, 3] <= np.minimum(z[k][:, :, 0], z[k][:, :, 1]))
                and np.all(z[k][:, :, 5] <= np.minimum(z[k][:, :, 0], z[k][:, :, 4]))
            )
        rng = np.random.default_rng(152791)
        out = {}
        for k, x in [
            ("box", z["box"]),
            ("cylinder", z["cylinder"]),
            ("material", np.concatenate([z["dominant"], z["dispersed"]], axis=1)),
        ]:
            draws = rng.integers(128, size=(10000, 128))
            out[k] = panel(x, draws)
            print(
                s,
                k,
                "exact",
                out[k]["centers"]["all"]["exact"],
                "instances",
                out[k]["centers"]["all"]["instance_f1"],
                "pass",
                out[k]["passed"],
            )
        res[str(s)] = out
    (root / "summary.json").write_text(
        json.dumps(res, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
