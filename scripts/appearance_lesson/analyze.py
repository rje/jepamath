import argparse, json
from pathlib import Path
import numpy as np
from instance_discovery.analyze import panel
from motion_grouping.analyze import describe


def run(root):
    rng = np.random.default_rng(170145)
    draws = {
        k: rng.integers(128, size=(10000, 128))
        for k in ("box", "cylinder", "material", "dominant", "dispersed")
    }
    report = {}
    for seed in (0, 1):
        out = {}
        dist = {}
        arms = {}
        for arm in ("fixed", "variable"):
            with np.load(root / "results" / f"plain{seed}-{arm}.npz") as z:
                sets = {}
                for k in ("box", "cylinder", "dominant", "dispersed"):
                    ids = [
                        r["seed"]
                        for f in sorted((root / k).glob("cell-*/manifest.json"))
                        for r in json.loads(f.read_text())["rows"]
                    ]
                    assert np.array_equal(z[k + "_ids"], ids) and len(set(ids)) == 128
                    x = z[k]
                    levels = (
                        np.arange(7) if k in ("box", "cylinder") else np.tile([3, 4], 5)
                    )
                    assert x.shape == (
                        128,
                        3 if len(levels) == 7 else 1,
                        len(levels),
                        6,
                    )
                    assert (x[:, :, :, 0] == levels).all() and (x >= 0).all()
                    assert (x[..., 2] <= np.minimum(x[..., 0], x[..., 1])).all() and (
                        x[..., 3] <= np.minimum(x[..., 0], x[..., 1])
                    ).all()
                    sets[k] = x
                sets["material"] = np.concatenate(
                    [sets["dominant"], sets["dispersed"]], axis=2
                )
            arms[arm] = {}
            for k, x in sets.items():
                for i, cond in enumerate(
                    ("color", "half", "gray") if x.shape[1] == 3 else ("color",)
                ):
                    xx = x[:, i]
                    q, p, h, m, cc, cm = np.moveaxis(xx, -1, 0)
                    metrics = panel(xx, draws[k])
                    valid = q > 0
                    every = ((q == p) & (h == q) & valid).sum(1) / valid.sum(1)
                    correct = ((q == p) & valid).sum(1) / valid.sum(1)
                    metrics["nonempty_exact"] = describe(correct, draws[k])
                    metrics["all_centers_on_distinct_pieces_nonempty"] = describe(
                        every, draws[k]
                    )
                    out.setdefault(k, {}).setdefault(cond, {})[arm] = metrics
                    arms[arm][k, cond] = correct
        for (k, c), scores in arms["variable"].items():
            diff = scores - arms["fixed"][k, c]
            out[k][c]["exact_gain"] = describe(diff, draws[k])
            dist[k, c] = diff[draws[k]].mean(1)
        pooled = (dist["box", "gray"] + dist["cylinder", "gray"]) / 2
        mean = (
            out["box"]["gray"]["exact_gain"][0]
            + out["cylinder"]["gray"]["exact_gain"][0]
        ) / 2
        out["pooled_gray_gain"] = [mean, *np.quantile(pooled, [0.025, 0.975]).tolist()]
        out["passed"] = bool(
            mean >= 0.20
            and out["pooled_gray_gain"][1] > 0
            and all(
                out[k]["color"]["exact_gain"][1] > -0.05
                for k in ("box", "cylinder", "material")
            )
        )
        out["absolute_color_discovery_pass"] = all(
            out[k]["color"]["variable"]["passed"]
            for k in ("box", "cylinder", "material")
        )
        print(
            seed,
            out["pooled_gray_gain"],
            out["passed"],
            out["absolute_color_discovery_pass"],
            flush=True,
        )
        report[str(seed)] = out
    (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
