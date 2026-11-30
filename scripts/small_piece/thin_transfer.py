"""Intervene on detector training with the old comparison head frozen on paired edits."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, frame_grid
from inventory_static.model import read, sha
from metric_geometry.score import vectors, squared_margin
from motion_grouping.analyze import describe
from palette_transfer.components import masks
from quantity_material.analyze import outcomes
from set_comparison.train import Comparator, region_features


def motion_detectors(root, seed):
    fit_lock = read(Path("scripts/small_piece/thin-lock.json"))
    dets = {}
    weights = {}
    for arm in ("ordinary", "small"):
        f = root / "results" / f"plain{seed}-{arm}.pt"
        ck = torch.load(f, weights_only=True, map_location="cpu")
        assert ck["seed"] == seed and ck["lock"] == fit_lock
        d = Detector().eval()
        d.load_state_dict(ck["detector"])
        dets[arm] = d
        weights[arm] = sha(f)

    def predict(grid, frames, info):
        return {arm: d(grid) for arm, d in dets.items()}

    return predict, weights


@torch.inference_mode()
def run(
    root, data, *, model_factory=motion_detectors, comparison=("small", "ordinary")
):
    lock = read(Path("scripts/visible_reservoir/edit-lock.json"))
    assert all(sha(data / n) == h for n, h in lock.items())
    rows = sorted(read(data / "rows.json"))
    assert len(rows) == 128 and all(
        rows[i][:2] == rows[i ^ 1][:2] and rows[i][2] != rows[i ^ 1][2]
        for i in range(128)
    )
    rng = np.random.default_rng(285933)
    draws = np.concatenate(
        [rng.integers(16 * c, 16 * c + 16, (10000, 16)) for c in range(4)], axis=1
    )

    def estimate(v):
        return describe(v.reshape(64, -1).mean(1), draws)

    summary = {}
    for seed in (0, 1):
        enc = patch_encoder(data, seed, lock, "cpu")
        h = Comparator("sum").eval()
        h.load_state_dict(
            torch.load(
                data / f"plain{seed}-varied.pt", weights_only=True, map_location="cpu"
            )
        )
        predict, weights = model_factory(root, seed)
        seq = {arm: [] for arm in weights}
        for _, _, _, sid in rows:
            with np.load(data / f"{sid}.npz") as z:
                frames = np.concatenate(
                    [z[k].reshape(-1, 128, 128, 3) for k in ("query", "bank")]
                )
                gray = view(frames, "gray")
                g = frame_grid(gray, z, enc)
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                for arm, logits in predict(g, gray, z).items():
                    fg = (logits.sigmoid()[:, 0].numpy() >= 0.5) & keep
                    seq[arm].extend(region_features(g, (masks(m, True) for m in fg)))
        vals = {}
        raw = {}
        for arm, sets in seq.items():
            x = pad_sequence(sets, batch_first=True)
            mask = (
                torch.arange(x.shape[1])[None]
                < torch.tensor([len(s) for s in sets])[:, None]
            )
            v = vectors(h, (x, mask)).reshape(128, 16, -1)
            q = v[:, :6].reshape(128, 2, 3, -1)
            b = v[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, -1)
            raw[arm] = squared_margin(q, b).numpy()
            vals[arm] = outcomes(raw[arm])
        stats = {
            k: {a: estimate(v[k]) for a, v in vals.items()}
            for k in ("both", "enlarged_five", "added_six", "order")
        }
        for k in stats:
            stats[k]["change"] = estimate(
                vals[comparison[0]][k] - vals[comparison[1]][k]
            )
        change = stats["both"]["change"]
        summary[seed] = dict(
            metrics=stats,
            transfer=change[0] >= 0.05 and change[1] > 0,
            detector_hashes=weights,
            head_hash=sha(data / f"plain{seed}-varied.pt"),
        )
        np.savez_compressed(
            root / f"edit-transfer-{seed}.npz", ids=[r[3] for r in rows], **raw
        )
        print(seed, stats["both"], flush=True)
    (root / "edit-transfer.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("data", type=Path)
    run(**vars(p.parse_args()))
