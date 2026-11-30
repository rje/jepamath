"""Replay unchanged, coarse and native detector choices with one fixed quantity comparator."""

import argparse, json
from pathlib import Path
import torch
import numpy as np
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from motion_grouping.analyze import describe
from pixel_detail.train import Refiner, luminance, detail_channel
from quantity_material.analyze import outcomes
from small_piece.thin_transfer import run as replay


def run(root, data, parents):
    lock = read(Path("scripts/pixel_detail/lock.json"))

    def factory(root, seed):
        parent = Detector().eval()
        f = parents / "results" / f"plain{seed}-small.pt"
        assert sha(f) == lock[f.name]
        parent.load_state_dict(
            torch.load(f, map_location="cpu", weights_only=True)["detector"]
        )
        models = {}
        weights = {"parent": sha(f)}
        for arm in ("coarse", "native"):
            f = root / "results" / f"plain{seed}-{arm}.pt"
            ck = torch.load(f, map_location="cpu", weights_only=True)
            assert ck["seed"] == seed and ck["mode"] == arm and ck["lock"] == lock
            model = Refiner().eval()
            model.load_state_dict(ck["refiner"])
            models[arm] = model
            weights[arm] = sha(f)

        def predict(grid, gray, info):
            base = parent(grid)
            im = luminance(gray, info, "cpu")
            return dict(
                parent=base,
                **{
                    arm: m(base, detail_channel(im, arm == "coarse"))
                    for arm, m in models.items()
                },
            )

        return predict, weights

    replay(root, data, model_factory=factory, comparison=("native", "coarse"))
    p = root / "edit-transfer.json"
    res = read(p)
    rng = np.random.default_rng(285933)
    draws = np.concatenate(
        [rng.integers(16 * c, 16 * c + 16, (10000, 16)) for c in range(4)], axis=1
    )
    for s in (0, 1):
        with (
            np.load(root / f"edit-transfer-{s}.npz") as new,
            np.load(parents / f"edit-transfer-{s}.npz") as old,
        ):
            assert np.array_equal(new["ids"], old["ids"]) and np.array_equal(
                np.sign(new["parent"]), np.sign(old["small"])
            )
            vals = [outcomes(new[k]) for k in ("native", "parent")]
            diff = describe(
                (vals[0]["both"] - vals[1]["both"]).reshape(64, -1).mean(1), draws
            )
        rec = res[str(s)]
        rec["joint_gain_over_parent"] = diff
        rec["qualifies_for_fresh_test"] = (
            rec["transfer"] and diff[0] >= 0.05 and diff[1] > 0
        )
    p.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "data", "parents"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
