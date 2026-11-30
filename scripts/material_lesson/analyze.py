import argparse, json
from pathlib import Path
import numpy as np
from layer_readout.analyze import compare_seed
from motion_grouping.analyze import describe
from palette_transfer.analyze import pooled
from palette_transfer.render import NAMES
from material_lesson.train import ARMS

SHAPES = ("box", "cylinder")
FAMILIES = ("repeat", "fresh")


def analyze(root):
    draws = np.random.default_rng(209173).integers(128, size=(2, 10000, 128))

    def ids(path):
        values = [
            r["seed"]
            for m in sorted(path.glob("cell-*/manifest.json"))
            for r in json.loads(m.read_text())["rows"]
        ]
        assert len(set(values)) == 128
        return values

    ids_by_panel = {
        family + "_" + s: ids(root / family / s) for family in FAMILIES for s in SHAPES
    }
    ids_by_panel["spacing"] = ids(root / "spacing")
    scores = {}
    for seed in (0, 1):
        full = compare_seed(
            root / "repeat", seed, *ARMS, draws[0], result_dir=root / "results"
        )
        masks = {}
        close = {}
        detail = {}
        all_gaps = {}
        for arm in (*ARMS, "random"):
            with np.load(root / "results" / f"plain{seed}-{arm}-appearance.npz") as z:
                for k, v in ids_by_panel.items():
                    assert np.array_equal(z[k + "_ids"], v)
                for mode in ("spacing", "spacing_cores"):
                    x = z[mode]
                    assert x.shape == (128, 2, 4, 4) and (x >= 0).all()
                    q, p, m, j = np.moveaxis(x, -1, 0)
                    assert (
                        (q == [5, 5, 6, 6]).all()
                        and (m <= np.minimum(q, p)).all()
                        and (j <= 1).all()
                    )
                    close[arm, mode] = ((q == p) & (q == m)).astype(float)
                    all_gaps[arm, mode] = {
                        "color_close_joined": describe(j[:, 0, 3], draws[0]),
                        "color_close_every_mask": describe(
                            close[arm, mode][:, 0, 3], draws[0]
                        ),
                    }
                for family in FAMILIES:
                    for idx, s in enumerate(SHAPES):
                        x = z[family + "_" + s]
                        assert x.shape == (128, 2, 4, 7, 5) and (x >= 0).all()
                        q, p, m, a, u = np.moveaxis(x, -1, 0)
                        assert (
                            (q == np.arange(7)).all()
                            and (m <= np.minimum(q, p)).all()
                            and (a <= u).all()
                        )
                        correct = (q == p) & (m == q)
                        masks[arm, family, s] = correct[..., 1:].mean(-1)
                        for c, cam in enumerate(("color", "gray")):
                            for i, appearance in enumerate(NAMES):
                                detail.setdefault(arm, {}).setdefault(
                                    family, {}
                                ).setdefault(s, {}).setdefault(cam, {})[
                                    appearance
                                ] = dict(
                                    nonempty_every_mask=describe(
                                        correct[:, c, i, 1:].mean(1), draws[idx]
                                    ),
                                    blank_false=describe(p[:, c, i, 0] > 0, draws[idx]),
                                )

        def values(arm, family, c, j):
            return [masks[arm, family, s][:, c, j] for s in SHAPES]

        def difference(a, b):
            return pooled([x - y for x, y in zip(a, b, strict=True)], draws)

        report = {}
        for family in FAMILIES:
            for c, cam in enumerate(("color", "gray")):
                for j, name in enumerate(NAMES):
                    fixed, varied = [values(arm, family, c, j) for arm in ARMS]
                    report.setdefault(family, {}).setdefault(cam, {})[name] = dict(
                        fixed=pooled(fixed, draws),
                        varied=pooled(varied, draws),
                        gain=difference(varied, fixed),
                        versus_fixed_gray=difference(
                            varied, values("fixed", family, 1, j)
                        ),
                    )
        for family in FAMILIES:
            for c, cam in enumerate(("color", "gray")):
                for j, name in enumerate(NAMES):
                    random = values("random", family, c, j)
                    report[family][cam][name].update(
                        random=pooled(random, draws),
                        versus_random=difference(
                            values("varied", family, c, j), random
                        ),
                    )
        gain = report["fresh"]["color"]["both"]["gain"]
        retain = [
            describe(
                masks["varied", "fresh", s][:, 0, 0]
                - masks["fixed", "fresh", s][:, 0, 0],
                draws[i],
            )[1]
            for i, s in enumerate(SHAPES)
        ]
        retain += [full["material"][c]["gain"][1] for c in ("color", "gray")]
        retain += [
            describe(
                close["varied", "spacing"][:, 0, 3]
                - close["fixed", "spacing"][:, 0, 3],
                draws[0],
            )[1]
        ]
        bridge = {
            arm: describe(
                close[arm, "spacing_cores"][:, 0, 3] - close[arm, "spacing"][:, 0, 3],
                draws[0],
            )
            for arm in ARMS
        }
        # Evaluate each practical single-camera choice on all material variants of each layout.
        material_camera = {}
        for arm, cam in (("fixed", 1), ("varied", 0), ("random", 0)):
            with np.load(root / "results" / f"plain{seed}-{arm}.npz") as source:
                t = np.concatenate(
                    [source[k][:, cam] for k in ("dominant", "dispersed")], axis=1
                )
                q, p, m = np.moveaxis(t[..., :3], -1, 0)
                material_camera[arm] = ((q == p) & (q == m)).mean(1)
        full.update(
            palettes=report,
            by_shape=detail,
            primary_pass=gain[0] >= 0.1 and gain[1] > 0,
            retention_lower=retain,
            retention_pass=min(retain) > -0.05,
            bridge_gain=bridge,
            spacing={
                arm: {
                    mode: all_gaps[arm, mode] for mode in ("spacing", "spacing_cores")
                }
                for arm in ARMS
            },
            gray_alternative=dict(
                material_color_varied_minus_gray_fixed=describe(
                    material_camera["varied"] - material_camera["fixed"], draws[0]
                ),
                close_color_varied_minus_gray_fixed=describe(
                    close["varied", "spacing"][:, 0, 3]
                    - close["fixed", "spacing"][:, 1, 3],
                    draws[0],
                ),
            ),
        )
        full["random_alternative"] = dict(
            material_color_varied_minus_random=describe(
                material_camera["varied"] - material_camera["random"], draws[0]
            ),
            close_color_varied_minus_random=describe(
                close["varied", "spacing"][:, 0, 3]
                - close["random", "spacing"][:, 0, 3],
                draws[0],
            ),
            close_random_core_recovery=describe(
                close["random", "spacing_cores"][:, 0, 3], draws[0]
            ),
        )
        scores[seed] = full
        print(
            seed,
            report["fresh"]["color"]["both"],
            full["primary_pass"],
            full["retention_pass"],
            flush=True,
        )
    (root / "summary.json").write_text(json.dumps(scores, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    analyze(**vars(p.parse_args()))
