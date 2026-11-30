"""Layout-paired transfer estimates, stratified by shape, and frozen-lesson replication."""

import argparse, json
from pathlib import Path
import numpy as np
from motion_grouping.analyze import describe
from layer_readout.analyze import compare_seed
from palette_transfer.render import NAMES


def pooled(values, draws):
    assert len(values) == len(draws) == 2
    boot = sum(v[ix].mean(1) for v, ix in zip(values, draws, strict=True)) / 2
    return [
        float(sum(v.mean() for v in values) / 2),
        *np.quantile(boot, [0.025, 0.975]).tolist(),
    ]


def analyze(root):
    lock = json.loads(Path(__file__).with_name("lock.json").read_text())
    draws = np.random.default_rng(202149).integers(128, size=(2, 10000, 128))
    shapes = ("box", "cylinder")
    ids = {}
    for k in (*shapes, "dominant", "dispersed", "spacing"):
        folder = root / "test" / k if k in shapes else root / k
        ids[k] = [
            row["seed"]
            for m in sorted(folder.glob("cell-*/manifest.json"))
            for row in json.loads(m.read_text())["rows"]
        ]
        assert len(set(ids[k])) == 128
    report = {
        "selected": lock["selected"],
        "adoption_on_original_test": lock["adopted"],
    }
    for seed in (0, 1):
        result = compare_seed(
            root / "test", seed, "wide", "narrow", draws[0], result_dir=root / "results"
        )
        gaps = {}
        focal_stats = {}
        for arm in ("wide", "narrow", "random", "cores"):
            values = {}
            per_shape = {}
            with np.load(root / "results" / f"plain{seed}-{arm}.npz") as z:
                for k in ids:
                    assert np.array_equal(z[k + "_ids"], ids[k])
                y = z["spacing"]
                assert y.shape == (128, 2, 4, 4)
                q, p, m, j = np.moveaxis(y, -1, 0)
                assert (
                    (q == [5, 5, 6, 6]).all()
                    and (m <= np.minimum(p, q)).all()
                    and (j <= 1).all()
                    and (y >= 0).all()
                )
                gaps[arm] = (q == p) & (q == m)
                focal_stats[arm] = dict(
                    joined=describe(j[:, 0, 3], draws[0]),
                    extra=describe(p[:, 0, 3] > q[:, 0, 3], draws[0]),
                    exact=describe(p[:, 0, 3] == q[:, 0, 3], draws[0]),
                )
                for si, k in enumerate(shapes):
                    x = z[k + "_palette"]
                    assert x.shape == (128, 2, 4, 7, 5) and (x >= 0).all()
                    assert np.array_equal(x[:, :, 0], z[k])
                    assert np.array_equal(
                        x[:, :, 0, 0], x[:, :, 1, 0]
                    ) and np.array_equal(x[:, :, 2, 0], x[:, :, 3, 0])
                    q, p, m, i, u = np.moveaxis(x, -1, 0)
                    assert (
                        (q == np.arange(7)).all()
                        and (m <= np.minimum(p, q)).all()
                        and (i <= u).all()
                    )
                    values[k] = (q == p) & (m == q)
                    cameras = {}
                    for c, cam in enumerate(("color", "gray")):
                        cameras[cam] = {}
                        for a, name in enumerate(NAMES):
                            hit = values[k][:, c, a, 1:].mean(1)
                            exact = (q[:, c, a, 1:] == p[:, c, a, 1:]).mean(1)
                            f1 = (
                                2 * m[:, c, a].sum(1) / (q[:, c, a] + p[:, c, a]).sum(1)
                            )
                            cameras[cam][name] = dict(
                                nonempty_every_mask=describe(hit, draws[si]),
                                nonempty_exact=describe(exact, draws[si]),
                                mask_f1=describe(f1, draws[si]),
                                blank_false=describe(p[:, c, a, 0] > 0, draws[si]),
                                class_exact={
                                    n: describe(p[:, c, a, n] == n, draws[si])
                                    for n in range(7)
                                },
                            )
                    per_shape[k] = cameras
            combined = {}
            for c, cam in enumerate(("color", "gray")):
                combined[cam] = {}
                for a, name in enumerate(NAMES):
                    means = [v[:, c, a, 1:].mean(1) for v in values.values()]
                    delta = [
                        x - v[:, c, 0, 1:].mean(1)
                        for x, v in zip(means, values.values(), strict=True)
                    ]
                    combined[cam][name] = dict(
                        every_mask=pooled(means, draws), change=pooled(delta, draws)
                    )
            main = combined["color"]["both"]
            result.setdefault("palette", {})[arm] = dict(
                shapes=per_shape,
                pooled=combined,
                transfer_pass=main["change"][1] > -0.05
                and main["every_mask"][1] > 0.75,
            )
        a, b = gaps["wide"], gaps["narrow"]
        gain = describe(b[:, 0, 3].astype(float) - a[:, 0, 3], draws[0])
        retention = [
            describe(b[:, 0, 2].astype(float) - a[:, 0, 2], draws[0])[1],
            *[
                result[k][c]["gain"][1]
                for k, c in (
                    ("box", "color"),
                    ("cylinder", "color"),
                    ("material", "color"),
                    ("material", "gray"),
                )
            ],
        ]
        result["fresh_spacing"] = dict(
            wide=describe(a[:, 0, 3], draws[0]),
            narrow=describe(b[:, 0, 3], draws[0]),
            gain=gain,
            retention_lower=retention,
            criteria_pass=gain[0] >= 0.1 and gain[1] > 0 and min(retention) > -0.05,
        )
        parent = lock["selected"]
        post = compare_seed(
            root / "test", seed, parent, "cores", draws[0], result_dir=root / "results"
        )
        with (
            np.load(root / "results" / f"plain{seed}-{parent}.npz") as parent_data,
            np.load(root / "results" / f"plain{seed}-cores.npz") as split_data,
        ):
            for k in ("box_palette", "cylinder_palette", "dominant", "dispersed"):
                x = parent_data[k]
                y = split_data[k]
                assert (
                    np.array_equal(x[..., 3:], y[..., 3:])
                    and (y[..., 1] >= x[..., 1]).all()
                )
            assert (
                split_data["spacing"][..., 1] >= parent_data["spacing"][..., 1]
            ).all()
        paired = gaps["cores"].astype(float) - gaps[parent]
        effect = describe(paired[:, 0, 3], draws[0])
        margins = [
            describe(paired[:, 0, 2], draws[0])[1],
            *[
                post[k][c]["gain"][1]
                for k, c in (
                    ("box", "color"),
                    ("cylinder", "color"),
                    ("material", "color"),
                    ("material", "gray"),
                )
            ],
        ]
        result["bridge"] = dict(
            panels=post,
            baseline=describe(gaps[parent][:, 0, 3], draws[0]),
            cores=describe(gaps["cores"][:, 0, 3], draws[0]),
            effect=effect,
            spacing_gain={
                cam: {
                    n: describe(paired[:, i, j], draws[0])
                    for j, n in enumerate(
                        ("five_wide", "five_narrow", "six_wide", "six_narrow")
                    )
                }
                for i, cam in enumerate(("color", "gray"))
            },
            color_close_diagnostics={
                parent: focal_stats[parent],
                "cores": focal_stats["cores"],
            },
            retention_lower=margins,
            criteria_pass=effect[0] >= 0.1 and effect[1] > 0 and min(margins) > -0.05,
        )
        report[str(seed)] = result
        selected = result["palette"][lock["selected"]]
        print(
            seed,
            selected["pooled"]["color"]["both"],
            selected["transfer_pass"],
            result["fresh_spacing"],
            result["absolute"],
            flush=True,
        )
    (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    analyze(**vars(p.parse_args()))
