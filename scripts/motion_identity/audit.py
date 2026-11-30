"""Verify image equality directly, count revealing views and quantify motion-energy cues."""

import argparse, json
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from scipy.stats import rankdata


def run(folder):
    energies = []
    records = []
    missing = {}
    for f in sorted(folder.glob("cell-*/manifest.json")):
        data = json.loads(f.read_text())
        for k, v in data["rejected"].items():
            missing[k] = missing.get(k, 0) + v
        for row in data["rows"]:
            with np.load(f.parent / f"{row['seed']}.npz") as z:
                frames = z["frames"]
                assert frames.shape == (2, 9, 128, 128, 3)
                assert np.array_equal(frames[:, 0], frames[:, -1]) and np.array_equal(
                    frames[0, -1], frames[1, -1]
                )
                assert abs(row["volume_ratio"] - 1) < 1e-9 and row["minimum_core"] >= 8
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                visible = (
                    abs(frames.astype(np.int16) - z["empty"]).max(-1) > 10
                ) & keep
                for m, n in zip(visible[:, 4], (1, 2), strict=True):
                    assert label(m, np.ones((3, 3)))[1] == n
                changes = np.abs(np.diff(frames.astype(np.int16), axis=1))
                energies.append(changes.sum(axis=(1, 2, 3, 4)).tolist())
                records.append(row["seed"])
    n = len(energies)
    assert len(set(records)) == n > 0
    x = np.array(energies)
    order = rankdata(x.flatten())
    auc = float((order[1::2].sum() - n * (n + 1) / 2) / n**2)
    out = dict(
        layouts=n,
        clips=2 * n,
        endpoint_exact_fraction=1.0,
        ideal_final_only_paired_accuracy=0.5,
        revealing_frame_reference_component_accuracy=1.0,
        mean_summed_rgb_change=x.astype(float).mean(0).tolist(),
        two_has_more_rgb_motion_within_pair=float(
            (x[:, 1] > x[:, 0]).mean() + 0.5 * (x[:, 0] == x[:, 1]).mean()
        ),
        motion_energy_auc=auc,
        rejected=missing,
    )
    (folder / "audit.json").write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    run(**vars(p.parse_args()))
