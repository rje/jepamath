import argparse, json
from pathlib import Path
import numpy as np
from combined_detection.train import METHODS
from motion_grouping.analyze import describe


def analyze(root):
    report = {}
    for seed in (0, 1):
        with np.load(root / "results" / f"plain{seed}.npz") as z:
            arrays = {}
            for k in ("box", "cylinder", "dominant", "dispersed"):
                ids = [
                    r["seed"]
                    for f in sorted((root / k).glob("cell-*/manifest.json"))
                    for r in json.loads(f.read_text())["rows"]
                ]
                x = z[k]
                levels = (
                    np.arange(7) if k in ("box", "cylinder") else np.tile([3, 4], 5)
                )
                assert len(set(ids)) == 128 and np.array_equal(z[k + "_ids"], ids)
                assert (
                    x.shape == (128, 2, len(levels), len(METHODS), 4) and (x >= 0).all()
                )
                q, p, h, m = np.moveaxis(x, -1, 0)
                assert (
                    (q == levels[None, None, :, None]).all()
                    and (h <= np.minimum(q, p)).all()
                    and (m <= np.minimum(q, p)).all()
                )
                for first in (2, 5):
                    assert (
                        x[:, :, :, first : first + 1, :3]
                        == x[:, :, :, first : first + 3, :3]
                    ).all()
                assert (p[:, :, :, 8:] == q[:, :, :, 8:]).all() and (
                    h[:, :, :, 8:] == q[:, :, :, 8:]
                ).all()
                arrays[k] = x
        arrays["material"] = np.concatenate(
            [arrays[k] for k in ("dominant", "dispersed")], axis=2
        )
        out = {}
        for k, x in arrays.items():
            d = np.random.default_rng(177088).integers(128, size=(10000, 128))
            out[k] = {}
            for i, c in enumerate(("color", "gray")):
                tmp = {}
                values = {}
                for j, method in enumerate(METHODS):
                    q, p, h, m = np.moveaxis(x[:, i, :, j], -1, 0)
                    values[method] = dict(
                        exact=(p == q).mean(1),
                        every_center=((p == q) & (h == q)).mean(1),
                        every_mask=((p == q) & (m == q)).mean(1),
                        mask_f1=2 * m.sum(1) / (q + p).sum(1),
                        extra_centers=(p - h).mean(1),
                        missed_centers=(q - h).mean(1),
                    )
                    tmp[method] = {
                        metric: describe(v, d) for metric, v in values[method].items()
                    }
                    tmp[method]["classwise_exact"] = {
                        str(n): describe(
                            ((q == p) & (q == n)).sum(1) / (q == n).sum(1), d
                        )
                        for n in np.unique(q)
                    }
                tmp["contrasts"] = {}
                for name, left, right, metric in [
                    ("primary_gain", "varied_destination", "heatmap", "every_mask"),
                    (
                        "gain_over_components",
                        "varied_destination",
                        "components",
                        "every_mask",
                    ),
                    (
                        "destination_over_nearest",
                        "varied_destination",
                        "varied_nearest",
                        "every_mask",
                    ),
                    (
                        "destination_over_prompt",
                        "varied_destination",
                        "varied_group",
                        "every_mask",
                    ),
                    (
                        "camera_training_center_gain",
                        "varied_group",
                        "fixed_group",
                        "every_center",
                    ),
                    (
                        "oracle_center_gain",
                        "oracle_varied_destination",
                        "varied_destination",
                        "every_mask",
                    ),
                ]:
                    tmp["contrasts"][name] = describe(
                        values[left][metric] - values[right][metric], d
                    )
                out[k][c] = tmp
        gain = out["material"]["color"]["contrasts"]["primary_gain"]
        out["primary_pass"] = gain[0] >= 0.1 and gain[1] > 0
        out["beats_components"] = (
            out["material"]["color"]["contrasts"]["gain_over_components"][1] > 0
        )
        out["discovery_pass"] = {}
        for c in ("color", "gray"):
            out["discovery_pass"][c] = all(
                out[k][c]["varied_destination"]["mask_f1"][1] > 0.8
                and all(
                    v[1] > 0.75
                    for v in out[k][c]["varied_destination"]["classwise_exact"].values()
                )
                for k in ("box", "cylinder", "material")
            )
        report[str(seed)] = out
        print(seed, gain, out["beats_components"], out["discovery_pass"], flush=True)
    (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    analyze(**vars(p.parse_args()))
