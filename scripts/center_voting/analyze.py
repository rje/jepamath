import argparse, json
from pathlib import Path
import numpy as np
from instance_discovery.analyze import panel
from motion_grouping.analyze import describe


def analyze(root):
    scores = {}
    for seed in (0, 1):
        with np.load(root / "results" / f"plain{seed}.npz") as z:
            sets = {}
            for k in ("box", "cylinder", "dominant", "dispersed"):
                ids = [
                    r["seed"]
                    for f in sorted((root / k).glob("cell-*/manifest.json"))
                    for r in json.loads(f.read_text())["rows"]
                ]
                assert np.array_equal(z[k + "_ids"], ids) and len(set(ids)) == 128
                a = z[k]
                levels = list(range(7)) if k in ("box", "cylinder") else [3, 4] * 5
                assert a.shape == (128, len(levels), 2, 6) and (a >= 0).all()
                assert (a[..., 0] == np.array(levels)[None, :, None]).all()
                assert (a[:, :, 0, 4:] == a[:, :, 1, 4:]).all()
                assert (a[..., 2] <= np.minimum(a[..., 0], a[..., 1])).all() and (
                    a[..., 3] <= np.minimum(a[..., 0], a[..., 1])
                ).all()
                sets[k] = a
            sets["material"] = np.concatenate(
                [sets["dominant"], sets["dispersed"]], axis=1
            )
        all_panels = {}
        for k, a in sets.items():
            out = {}
            delta = {}
            draws = np.random.default_rng(165141).integers(128, size=(10000, 128))
            for i, method in enumerate(("heatmap", "voting")):
                x = a[:, :, i]
                q, p, h, m, cc, cm = np.moveaxis(x, -1, 0)
                out[method] = panel(x, draws)
                metrics = dict(
                    every_piece=((p == q) & (h == q)),
                    exact=p == q,
                    all_masks=(m == q) & (p == q),
                    over=p > q,
                    under=p < q,
                )
                out[method]["center_errors"] = {}
                for name, value in metrics.items():
                    vals = value.mean(1)
                    delta[name] = delta.get(name, 0) + (1 if i else -1) * vals
                    out[method]["center_errors"][name] = describe(vals, draws)
            out["gain"] = {key: describe(val, draws) for key, val in delta.items()}
            all_panels[k] = out
        gain = all_panels["material"]["gain"]["every_piece"]
        all_panels["improvement_pass"] = gain[0] >= 0.10 and gain[1] > 0
        all_panels["discovery_pass"] = all(
            all_panels[k]["voting"]["passed"] for k in ("box", "cylinder", "material")
        )
        scores[str(seed)] = all_panels
        print(
            seed,
            gain,
            all_panels["improvement_pass"],
            all_panels["discovery_pass"],
            flush=True,
        )
    (root / "summary.json").write_text(json.dumps(scores, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    analyze(**vars(p.parse_args()))
