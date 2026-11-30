"""Estimate paired treatment effects and the frozen vector-length replication."""

import argparse, json
from pathlib import Path
import numpy as np
from inventory_static.model import read
from motion_grouping.analyze import describe
from quantity_lesson.analyze import summarize
from quantity_material.analyze import outcomes


def draws(rng, n):
    return np.concatenate(
        [rng.integers(c * n, (c + 1) * n, (10000, n)) for c in range(4)], axis=1
    )


def gain(v, draw):
    ci = describe(v, draw)
    return dict(interval=ci, pass_gain=ci[0] >= 0.05 and ci[1] > 0)


def run(root, edit_root):
    rng = np.random.default_rng(267844)
    scene_draw = draws(rng, 32)
    edit_draw = draws(rng, 16)
    result = {}
    for name, offsets in (("primary", (0, 1, 2)), ("six", (2, 3))):
        result[name] = {}
        ids = [
            [
                r["seed"]
                for m in sorted(
                    (root / name / "test" / fam).glob("cell-*/manifest.json")
                )
                for r in read(m)["rows"]
            ]
            for fam in ("dominant", "dispersed")
        ]
        for seed in (0, 1):
            systems = {}
            effects = {}
            with np.load(root / "results" / f"{name}-{seed}.npz") as z:
                assert all(
                    np.array_equal(z[k], v)
                    for k, v in zip(("left_ids", "right_ids"), ids, strict=True)
                )
                for k in ("tally", "oracle"):
                    vals, systems[k] = summarize(z, offsets, scene_draw, k)
                    if k == "oracle":
                        assert all(np.all(v == 1) for v in vals.values())
                for rule in ("raw", "normalized"):
                    arms = {}
                    for arm in ("side", "sequence", "shuffled", "varied"):
                        for regions in ("detected", "reference"):
                            tag = f"{arm}_{rule}_{regions}"
                            vals, systems[tag] = summarize(z, offsets, scene_draw, tag)
                            if regions == "detected":
                                arms[arm] = vals
                    for baseline in ("sequence", "shuffled", "varied"):
                        delta = arms["side"]["cross"] - arms[baseline]["cross"]
                        g = gain(delta, scene_draw)
                        if name == "primary":
                            ci = describe(
                                arms["side"]["same_0"] - arms[baseline]["same_0"],
                                scene_draw,
                            )
                            g.update(ordinary_three_four=ci, retention=ci[1] > -0.05)
                        effects[f"{rule}_vs_{baseline}"] = g
            result[name][seed] = dict(systems=systems, effects=effects)
    manifest = sorted(
        (c, i, fam, row["seed"])
        for c in range(4)
        for fam in ("dominant", "dispersed")
        for i, row in enumerate(
            [
                u
                for u in read(edit_root / "qualified" / f"cell-{c}/manifest.json")[
                    "rows"
                ]
                if u["family"] == fam
            ]
        )
    )
    ids = [row[-1] for row in manifest]
    result["edits"] = {}
    for seed in (0, 1):
        values = {}
        systems = {}
        effects = {}
        with np.load(root / "results/edits" / f"plain{seed}.npz") as z:
            assert np.array_equal(z["ids"], ids)
            for system in sorted(set(z.files) - {"ids"}):
                vals = outcomes(z[system])
                values[system] = vals
                report = {}
                for tag, v in vals.items():
                    report[tag] = dict(
                        all=describe(v.reshape(64, -1).mean(1), edit_draw),
                        from_three=describe(v[:, 0].reshape(64, 2).mean(1), edit_draw),
                        from_four=describe(v[:, 1].reshape(64, 2).mean(1), edit_draw),
                    )
                systems[system] = report
            assert systems["tally_reference"]["both"]["all"][0] == 1
            for suffix in ("_raw_detected", "_detected"):
                for baseline in ("sequence", "shuffled", "varied"):
                    diff = (
                        values["side" + suffix]["both"]
                        - values[baseline + suffix]["both"]
                    )
                    effects["side" + suffix + "_vs_" + baseline] = gain(
                        diff.reshape(64, -1).mean(1), edit_draw
                    )
            diff = (
                values["varied_raw_detected"]["both"]
                - values["varied_detected"]["both"]
            )
            effects["older_length_replication"] = gain(
                diff.reshape(64, -1).mean(1), edit_draw
            )
        exact = all(
            systems["side_raw_detected"][metric][condition][1] > 0.75
            for metric in ("both", "enlarged_five", "added_six")
            for condition in ("from_three", "from_four")
        )
        result["edits"][seed] = dict(systems=systems, effects=effects, absolute=exact)
        print(seed, effects, flush=True)
    (root / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "edit_root"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
