"""Re-render identical moving pieces on original and recolored trays to measure negative-example yield."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from inventory_static.model import read
from inventory_static.render import Reject
from motion_grouping.render import path, render_paths
from palette_transfer.render import settings
from pixel_detail.focal_paint import PAINTS
from small_piece.thin_start import start


def build(source, out, cell):
    src = source / f"cell-{cell}"
    dest = out / f"cell-{cell}"
    dest.mkdir(exist_ok=True, parents=True)
    accepted = []
    rejected = Counter()
    for row in read(src / "manifest.json")["rows"]:
        sid = row["seed"]
        n = row["quantity"]
        physical, _, _ = start(sid, cell, n, row["near"])
        base, xy, big, thin = physical
        alt = settings(base, sid)[2]
        rng = np.random.default_rng([sid, 295789])
        routes = [
            path(rng, xy, big, j, np.asarray(base.scene.box.inner_size) / 2)
            for j in range(n)
        ]
        records = {}
        levels = {}
        for size, dims in (("large", big), ("thin", thin)):
            try:
                branches = []
                for tray in (base, alt):
                    v, meta = render_paths(
                        tray, sid, xy, dims, routes, focal_color=PAINTS[0]
                    )
                    branches.append(v)
                    assert min(m["iou"] for m in meta["measures"]) >= 0.95
                original, changed = branches
                if size == "thin":
                    k = "low" if row["low"]["paint"] == 0 else "high"
                    with np.load(src / f"{sid}.npz") as previous:
                        assert np.array_equal(original["clips"], previous[k])
                assert not np.array_equal(original["empty"], changed["empty"])
                for label, v in zip(("original", "changed"), branches, strict=True):
                    records[size + "_" + label] = v["clips"]
                    records.update({k: v[k] for k in ("box", "ring", "hopper")})
                levels[size] = True
            except Reject as e:
                rejected[f"{size}: {e}"] += 1
        if levels:
            np.savez_compressed(dest / f"{sid}.npz", **records)
            accepted.append(dict(seed=sid, sizes=list(levels)))
    (dest / "manifest.json").write_text(
        json.dumps(
            dict(
                rows=accepted,
                rejected=rejected,
                total=len(read(src / "manifest.json")["rows"]),
            )
        )
    )
    print(cell, len(accepted), rejected, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("cell", type=int)
    build(**vars(p.parse_args()))
