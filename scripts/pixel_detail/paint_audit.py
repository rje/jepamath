"""Check paired video-only curriculum before fitting either paint distribution."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from inventory_static.model import read, sha
from motion_grouping.footprints import motion_target


def audit(root, count):
    unique = set()
    result = []
    for cell in range(4):
        folder = root / f"cell-{cell}"
        rows = read(folder / "manifest.json")["rows"]
        assert len(rows) == count and set(
            Counter((v["quantity"], v["near"]) for v in rows).values()
        ) == {count // 8}
        gains = []
        overlaps = []
        weights = []
        for r in rows:
            sid = r["seed"]
            assert sid not in unique
            unique.add(sid)
            p = folder / f"{sid}.npz"
            with np.load(p) as z:
                assert set(z.files) == {"low", "high", "empty", "ring", "hopper", "box"}
                for k in ("low", "high"):
                    cams = z[k]
                    n = r["quantity"]
                    assert cams.shape == (n, 9, 128, 128, 3)
                    m = np.stack([motion_target(clip) for clip in cams])
                    assert not (m.sum(0) > 1).any() and (m.sum((1, 2)) >= 8).all()
                    assert int(m[-1].sum()) == r[k]["focal_area"]
                    overlaps.append(r[k]["min_iou"])
            gains.append(r["high"]["level"] - r["low"]["level"])
            weights.append([p.name, sha(p)])
        assert min(gains) > 0 and np.mean(gains) >= 8 and min(overlaps) >= 0.95
        result.append(
            dict(
                cell=cell,
                layouts=count,
                mean_contrast_gap=float(np.mean(gains)),
                min_iou=min(overlaps),
                files=weights,
            )
        )
    (root / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "qualified",
        len(unique),
        [round(r["mean_contrast_gap"], 1) for r in result],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("count", type=int)
    audit(**vars(p.parse_args()))
