"""Verify the stratification, motion signal and independent ending masks."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from appearance.frames import view
from motion_grouping.render import motion_target


def audit(root):
    ids = set()
    strata = Counter()
    rejected = Counter()
    overlaps = []
    contamination = []
    clear = []
    gaps = []
    for cell in range(4):
        folder = root / f"cell-{cell}"
        manifest = json.loads((folder / "manifest.json").read_text())
        rejected.update(manifest["rejections"])
        for row in manifest["rows"]:
            seed = row["seed"]
            n = row["n"]
            assert seed not in ids and (seed - 213000000) // 10000 == cell
            strata[cell, n, seed % 4] += 1
            ids.add(seed)
            assert 0 < row["neighbor"] < n
            with np.load(folder / f"{seed}.npz") as z:
                frames, refs = z["frames"], z["reference"]
                assert frames.shape == (9, 128, 128, 3) and refs.shape == (n, 128, 128)
                assert (
                    not (refs.sum(0) > 1).any()
                    and label(refs.any(0), np.ones((3, 3)))[1] == n
                )
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                assert not (refs & ~keep).any()
                color = []
                for c, cam in enumerate(("color", "gray")):
                    observed = view(frames, cam)
                    moving = motion_target(observed[::-1]) & keep
                    assert not motion_target(np.repeat(observed[-1:], 9, 0)).any()
                    iou = (moving & refs[0]).sum() / (moving | refs[0]).sum()
                    leak = (moving & refs[1:].any(0)).sum()
                    assert (
                        np.isclose(iou, row["motion_iou"][c])
                        and leak == row["stationary_contamination"][c]
                    )
                    color.append(iou)
                overlaps.append(color)
                contamination.append(row["stationary_contamination"])
            gaps.append(row["gap"])
            clear.append(row["minimum_swept_clearance"])
    assert (
        len(ids) == 128
        and len(strata) == 32
        and set(strata.values()) == {4}
        and min(clear) >= 0.001 - 1e-10
        and max(gaps) <= 3
    )
    out = dict(
        layouts=len(ids),
        frames=len(ids) * 9,
        per_count=64,
        per_cell_count_palette=4,
        minimum_motion_iou=np.min(overlaps, 0).tolist(),
        median_motion_iou=np.median(overlaps, 0).tolist(),
        maximum_stationary_contamination=np.max(contamination, 0).tolist(),
        minimum_swept_clearance=min(clear),
        median_terminal_gap=float(np.median(gaps)),
        rejected=dict(rejected),
    )
    (root / "audit.json").write_text(json.dumps(out, indent=2))
    print(out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    audit(**vars(p.parse_args()))
