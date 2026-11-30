import argparse, json
from pathlib import Path
import numpy as np
from gap_lesson.train import ARMS
from layer_readout.analyze import compare_seed
from motion_grouping.analyze import describe


def summarize(root, folder, ids, seed, draws):
    full = compare_seed(root, seed, *ARMS, draws, result_dir=folder)
    spacing = {}
    for arm in ARMS:
        with np.load(folder / f"plain{seed}-{arm}-spacing.npz") as z:
            assert np.array_equal(z["ids"], ids)
            x = z["scores"]
            assert x.shape == (128, 2, 4, 4) and (x >= 0).all()
            q, p, m, join = np.moveaxis(x, -1, 0)
            assert (
                (q == [5, 5, 6, 6]).all()
                and (m <= np.minimum(q, p)).all()
                and (join <= 1).all()
            )
            spacing[arm] = dict(
                exact=p == q,
                every_mask=(q == p) & (m == q),
                joined=join,
                under=p < q,
            )
    cells = {}
    for c, cam in enumerate(("color", "gray")):
        for j, label in enumerate(
            ("five_wide", "five_narrow", "six_wide", "six_narrow")
        ):
            entry = {}
            for arm, metrics in spacing.items():
                entry[arm] = {
                    k: describe(v[:, c, j], draws) for k, v in metrics.items()
                }
            for k in ("every_mask", "joined"):
                a, b = [spacing[arm][k][:, c, j].astype(float) for arm in ARMS]
                entry[k + "_gain"] = describe(b - a, draws)
            cells.setdefault(cam, {})[label] = entry
    gain = cells["color"]["six_narrow"]["every_mask_gain"]
    retention = [
        cells["color"]["six_wide"]["every_mask_gain"][1],
        *[
            full[k][c]["gain"][1]
            for k, c in (
                ("box", "color"),
                ("cylinder", "color"),
                ("material", "color"),
                ("material", "gray"),
            )
        ],
    ]
    full.update(
        spacing=cells,
        primary_pass=gain[0] >= 0.1 and gain[1] > 0,
        retention_pass=min(retention) > -0.05,
    )
    material = {}
    for arm in ARMS:
        with np.load(folder / f"plain{seed}-{arm}.npz") as z:
            x = np.concatenate([z["dominant"], z["dispersed"]], axis=2)
            q, p, m = np.moveaxis(x[..., :3], -1, 0)
            material[arm] = ((q == p) & (q == m)).mean(2)
    exact = {
        arm: dict(
            six_narrow=spacing[arm]["every_mask"][:, 0, 3],
            color_material=material[arm][:, 0],
            gray_material=material[arm][:, 1],
        )
        for arm in ARMS
    }
    return full, exact


def analyze(root):
    draws = np.random.default_rng(196411).integers(128, size=(10000, 128))
    ids = [
        r["seed"]
        for m in sorted((root.parent / "test").glob("cell-*/manifest.json"))
        for r in json.loads(m.read_text())["rows"]
    ]
    assert len(set(ids)) == 128
    scores = {}
    for seed in (0, 1):
        trained, primary = summarize(root, root / "results", ids, seed, draws)
        random, controls = summarize(root, root / "results/random", ids, seed, draws)
        contrasts = {}
        for arm in ARMS:
            contrasts[arm] = {
                k: describe(controls[arm][k].astype(float) - v, draws)
                for k, v in primary[arm].items()
            }
        trained["random_feature_control"] = random
        trained["random_minus_pretrained"] = contrasts
        trained["random_within_five_points"] = all(
            v[1] > -0.05 for v in contrasts["narrow"].values()
        )
        scores[seed] = trained
        print(
            seed,
            trained["spacing"]["color"]["six_narrow"]["every_mask_gain"],
            trained["primary_pass"],
            trained["retention_pass"],
            trained["absolute"],
            contrasts["narrow"],
            flush=True,
        )
    (root / "summary.json").write_text(json.dumps(scores, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    analyze(**vars(p.parse_args()))
