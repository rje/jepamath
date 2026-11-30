"""Verify isolated spacing at five and six objects against empty and removal RGB."""

import argparse, json
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from inventory_material.exact import scene, render_stocks
from combined_detection.coverage import measure


def audit(root, n):
    ids = set()
    gaps = []
    areas = []
    cores = []
    rejections = 0
    for cell in range(4):
        folder = root / f"cell-{cell}"
        manifest = json.loads((folder / "manifest.json").read_text())
        assert len(manifest["rows"]) == n // 4
        rejections += sum(manifest["rejections"].values())
        for row in manifest["rows"]:
            seed = row["seed"]
            assert seed not in ids
            ids.add(seed)
            empty = render_stocks(scene(seed, cell), 0.018, [[]], "cylinder")[0][
                0
            ].astype(np.int16)
            with np.load(folder / f"{seed}.npz") as z:
                masks = z["reference"]
                rgb = z["frames"].astype(np.int16)
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                for i, count in enumerate((5, 5, 6, 6)):
                    m = masks[i, :count]
                    visible = abs(rgb[i] - empty).max(-1) > 10
                    assert np.array_equal(visible, m.any(0)) and not (m & ~keep).any()
                    assert (
                        label(visible, np.ones((3, 3)))[1] == count
                        and not (m.sum(0) > 1).any()
                    )
                    assert measure(m)[-1] == row["gaps"][i]
                for i in (0, 2):
                    assert row["gaps"][i] >= 5 and row["gaps"][i + 1] <= 3
                    assert np.array_equal(masks[i, 1:], masks[i + 1, 1:])
                    assert not (
                        (abs(rgb[i] - rgb[i + 1]).max(-1) > 10)
                        & ~(masks[i, 0] | masks[i + 1, 0])
                    ).any()
                for f in (0, 1):
                    assert np.array_equal(masks[f, :5], masks[f + 2, :5])
                areas.append([int(m.sum()) for m in masks[:, 0]])
                gaps.append(row["gaps"])
                cores.append(row["minimum_core"])
    assert min(cores) >= 8 and len(ids) == n
    out = dict(
        layouts=n,
        images=n * 4,
        median_gaps=np.median(gaps, 0).tolist(),
        median_focal_areas=np.median(areas, 0).tolist(),
        min_core=min(cores),
        rejected=rejections,
    )
    (root / "audit.json").write_text(json.dumps(out, indent=2))
    print(out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("n", type=int)
    audit(**vars(p.parse_args()))
