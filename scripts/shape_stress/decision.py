"""Validate the paired output and apply the previously registered intervention rule."""

import argparse, json
from pathlib import Path
import numpy as np
from motion_grouping.analyze import describe


def decide(root):
    folder = root / "results"
    reported = json.loads((folder / "summary.json").read_text())
    ids = [
        r["seed"]
        for f in sorted((root / "confirm").glob("cell-*/manifest.json"))
        for r in json.loads(f.read_text())["rows"]
    ]
    assert len(set(ids)) == 128
    effects = {"elongation": "elongated_minus_ordinary", "size": "large_minus_regular"}
    gates = {k: [] for k in effects}
    draws = np.random.default_rng(154367).integers(128, size=(10000, 128))
    for s in (0, 1):
        parent = f"plain{s}"
        with np.load(folder / f"{parent}.npz") as z:
            assert np.array_equal(z["layouts"], ids)
            assert z["metrics"].tolist() == [
                "one_center",
                "miss",
                "split",
                "best_iou",
                "mask_found",
                "exact_count",
                "off_object",
            ]
            a = z["scores"]
            assert a.shape == (128, 2, 2, 2, 7) and np.isfinite(a).all()
            assert (a[..., :3].sum(-1) == 1).all()
            assert ((a[..., 3] >= 0) & (a[..., 3] <= 1)).all()
            assert ((a[..., 3] >= 0.5) == a[..., 4]).all()
            for index, (name, contrast) in enumerate(effects.items()):
                one = a[..., 0]
                values = (
                    (one[:, :, :, 1] - one[:, :, :, 0])
                    if index == 0
                    else (one[:, :, 1, :] - one[:, :, 0, :])
                )
                ci = describe(values.mean(axis=(1, 2)), draws)
                assert np.allclose(ci, reported[parent]["one_center"][contrast])
                gates[name].append(ci[0] <= -0.10 and ci[2] < 0)
    selected = [key for key, value in gates.items() if all(value)]
    result = dict(
        qualifications=gates,
        intervention=(
            "both" if len(selected) == 2 else selected[0] if selected else "none"
        ),
    )
    (root / "decision.json").write_text(json.dumps(result, indent=2))
    print(result["intervention"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    decide(**vars(p.parse_args()))
