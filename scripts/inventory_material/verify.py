"""Remeasure selected pairs from pixels; quantify available single-object size cues."""

import argparse
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import find_objects, label


def verify(root, exact_extremes=False, exact_aspect=False):
    layouts = []
    for f in sorted(root.glob("cell-*/manifest.json")):
        for row in json.loads(f.read_text())["rows"]:
            with np.load(f.parent / f"{row['seed']}.npz") as z:
                mask = np.abs(z["frames"].astype(np.int16) - z["empty"]).max(-1) > 10
                mask &= z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                assert mask.shape == (5, 2, 128, 128)
                cues = []
                for pair, group in enumerate(mask):
                    features = []
                    aspects = []
                    for c, image in enumerate(group):
                        cc, n = label(image, np.ones((3, 3)))
                        assert n == 3 + c
                        if exact_aspect:
                            boxes = [
                                (sy.stop - sy.start, sx.stop - sx.start)
                                for sy, sx in find_objects(cc)
                            ]
                            aspects.append(max(max(side) / min(side) for side in boxes))
                        areas = np.bincount(cc.ravel())[1:]
                        padded = np.pad(image, 1).astype(np.int16)
                        outline = sum(
                            np.abs(np.diff(padded, axis=axis)).sum() for axis in (0, 1)
                        )
                        assert [int(areas.sum()), int(outline)] == row["signatures"][
                            pair
                        ]
                        obj = row["displays"][pair][c]
                        assert obj["min_core"] >= 8
                        if "half_extents_m" in obj:
                            h = np.asarray(obj["half_extents_m"])
                            volume = 8 * h.prod(1).sum()
                        else:
                            volume = np.pi * 0.044 * np.square(obj["radii_m"]).sum()
                        assert np.isclose(
                            volume,
                            row["material"] * np.pi * row.get("height_m", 0.044),
                            rtol=1e-9,
                            atol=0,
                        )
                        features.append([areas.max(), areas.min()])
                    if exact_aspect and aspects[0] != aspects[1]:
                        raise ValueError(
                            "Maximum component aspect ratio differs in a matched pair"
                        )
                    cues.append(features)
                layouts.append(cues)
    assert layouts
    x = np.array(layouts)
    # Compare matched banks directly and also choose between them given an independent query.
    gap = x[:, :, 1] - x[:, :, 0]
    if exact_extremes and np.any(gap != 0):
        raise ValueError("Extreme piece areas differ in a matched pair")
    bycue = {}
    for col, name in enumerate(("largest", "smallest")):
        ratio = (gap[:, :, col] > 0).mean() + 0.5 * (gap[:, :, col] == 0).mean()
        hit = []
        for i in range(5):
            q = x[:, i, :, col]
            b = x[..., col][:, np.arange(5) != i]
            dist = np.abs(q[:, :, None, None] - b[:, None, :, :]).mean(2)
            m = (dist[:, :, 1] - dist[:, :, 0]) * np.array([1, -1])
            hit.append((m > 0) + 0.5 * (m == 0))
        bycue[name] = dict(
            four_larger=float(ratio),
            bank_three=float(np.mean(hit, axis=(0, 1))[0]),
            bank_four=float(np.mean(hit, axis=(0, 1))[1]),
        )
    return dict(
        layouts=len(x),
        image_pairs=len(x) * 5,
        images=len(x) * 10,
        physically_matched_volume=True,
        maximum_component_aspect_matched=True if exact_aspect else None,
        exact_rgb_extreme_areas=bool(np.all(gap == 0)),
        exact_rgb_area_and_perimeter=True,
        individual_cues=bycue,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--exact-extremes", action="store_true")
    p.add_argument("--exact-aspect", action="store_true")
    a = p.parse_args()
    d = verify(a.root, a.exact_extremes, a.exact_aspect)
    (a.root / "audit.json").write_text(json.dumps(d, indent=2) + "\n")
    print(d)
