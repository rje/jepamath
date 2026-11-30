import argparse, json, colorsys
from collections import Counter
from pathlib import Path
import numpy as np
from motion_grouping.render import motion_target
from material_lesson.render import OBJECTS, TRAYS, FRESH_OBJECTS, FRESH_TRAYS


def outside(rgba, excluded):
    hue = colorsys.rgb_to_hsv(*rgba[:3])[0]
    return all(
        abs((hue - colorsys.rgb_to_hsv(*rgb[:3])[0] + 0.5) % 1 - 0.5) > 15 / 360 - 1e-12
        for rgb in excluded
    )


def audit(root, source, total):
    stats = []
    counts = np.zeros((4, 4, 4), int)
    ids = set()
    rejects = 0
    for cell in range(4):
        f = root / f"cell-{cell}"
        manifest = json.loads((f / "manifest.json").read_text())
        ref = source / "wide" / f"cell-{cell}"
        old = json.loads((ref / "manifest.json").read_text())["rows"]
        rows = manifest["rows"]
        assert len(rows) == len(old) == total // 4 and [r["seed"] for r in rows] == [
            r["seed"] for r in old
        ]
        rejects += manifest["rejected_colors"]
        for rec in rows:
            seed = rec["seed"]
            k = rec["kind"]
            n = rec["objects"]
            assert seed not in ids
            ids.add(seed)
            counts[cell, n - 2, k] += 1
            if k & 1:
                assert outside(rec["object_rgba"], OBJECTS + FRESH_OBJECTS)
            if k & 2:
                assert outside(rec["tray_rgba"], TRAYS + FRESH_TRAYS)
            name = f"{seed}.npz"
            with np.load(f / name) as z, np.load(ref / name) as c:
                for field in ("ring", "hopper", "box"):
                    assert np.array_equal(z[field], c[field])
                assert np.array_equal(z["empty"], c["empty"]) == bool(not k & 2)
                m = z["reference"]
                clips = z["clips"]
                t = np.stack([motion_target(a) for a in clips])
                q = (t & m).sum((1, 2)) / (t | m).sum((1, 2))
                assert (
                    q.min() >= 0.95
                    and not (t.sum(0) > 1).any()
                    and np.array_equal(clips, c["clips"]) == (k == 0)
                )
                core = min(v["min_core"] for v in rec["motion"])
                assert core >= 8
                stats.append([q.min(), rec["minimum_reference_iou"], core])
    assert (counts.sum(0) == total // 16).all() and len(ids) == total
    if total >= 64:
        assert (counts == total // 64).all()
    mins = np.min(stats, 0)
    out = dict(
        layouts=total,
        clips=int((counts.sum((0, 2)) * np.arange(2, 6)).sum()),
        counts_by_cell_quantity_palette=counts.tolist(),
        rejected_color_draws=rejects,
        min_motion_iou=float(mins[0]),
        minimum_cross_palette_reference_iou=float(mins[1]),
        minimum_visible_core=int(mins[2]),
    )
    (root / "audit.json").write_text(json.dumps(out, indent=2))
    print(total, out["clips"], mins, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("total", type=int)
    audit(**vars(p.parse_args()))
