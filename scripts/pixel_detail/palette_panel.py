"""Cross four focal paints and two trays on identical, independently checked geometry."""

import argparse, json
from pathlib import Path
import numpy as np
from appearance.frames import luma
from inventory_static.model import read
from inventory_material.exact import render_stocks
from palette_transfer.render import OBJECTS, settings
from pixel_detail.focal_paint import PAINTS
from small_piece.thin_start import start


def render(root, cell):
    folder = root / "geometry" / f"cell-{cell}"
    dest = root / "scenes" / folder.name
    dest.mkdir(exist_ok=True, parents=True)
    rows = read(folder / "manifest.json")["rows"]
    assert len(rows) == 32
    summary = []
    for row in rows:
        sid = row["seed"]
        physical, _, _ = start(sid, cell, 6, row["near"])
        base, xy, large, thin = physical
        colors = (*PAINTS, *OBJECTS)
        frames = []
        empty = []
        diffs = []
        overlaps = []
        with np.load(folder / f"{sid}.npz") as orig:
            refs = orig["objects"]
            seg_by_size = {}
            for tray in (base, settings(base, sid)[2]):
                blank = render_stocks(tray, 0.018, [[]])[0][0]
                empty.append(blank)
                for i, dims in enumerate((large, thin)):
                    parts = list(zip(xy, dims, strict=True))
                    without = render_stocks(tray, 0.018, [parts[:-1]])[0][0]
                    for j, paint in enumerate(colors):
                        images, seg = render_stocks(
                            tray, 0.018, [parts], focal_color=paint
                        )
                        im = images[0]
                        ids = seg[0]
                        if i in seg_by_size:
                            assert np.array_equal(ids, seg_by_size[i])
                        else:
                            seg_by_size[i] = ids
                        if len(empty) == 1 and j == sid % 2:
                            assert np.array_equal(im, orig["images"][i])
                        ref = refs[i, -1]
                        visible = abs(im.astype(np.int16) - without).max(-1) > 10
                        overlaps.append((visible & ref).sum() / (visible | ref).sum())
                        delta = abs(luma(im).astype(np.int16) - luma(without))
                        diffs.append(float(delta[ref].mean()))
                        frames.append(im)
            assert np.array_equal(empty[0], orig["empty"]) and not np.array_equal(
                empty[0], empty[1]
            )
            np.savez_compressed(
                dest / f"{sid}.npz",
                frames=np.array(frames).reshape(2, 2, 4, 128, 128, 3),
                blanks=empty,
                objects=refs,
                **{k: orig[k] for k in ("box", "hopper", "ring")},
            )
        summary.append(
            dict(
                seed=sid,
                contrast=np.array(diffs).reshape(2, 2, 4).tolist(),
                removal_iou=np.array(overlaps).reshape(2, 2, 4).tolist(),
            )
        )
    (dest / "manifest.json").write_text(json.dumps(summary))
    print(cell, len(rows), min(np.min(v["removal_iou"]) for v in summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int)
    render(**vars(p.parse_args()))
