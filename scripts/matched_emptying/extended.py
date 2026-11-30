"""Stage the physically shared added piece on the two material-matched stock specifications."""

import argparse
import json
from pathlib import Path
import numpy as np
from inventory_static.model import read
from quantity_extension.render import signature


def run(root, dest, family, cell):
    base = root / family / f"cell-{cell}"
    ext = root / "extension" / family / f"cell-{cell}"
    out = dest / family / f"cell-{cell}"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for row, extra in zip(
        read(base / "manifest.json")["rows"],
        read(ext / "manifest.json")["rows"],
        strict=True,
    ):
        sid = row["seed"]
        assert sid == extra["seed"]
        displays = []
        signatures = []
        with np.load(ext / f"{sid}.npz") as z:
            hist = z["frames"]
            assert hist.shape[:3] == (2, 5, 2)
            keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
            for i, (specs, add) in enumerate(
                zip(row["displays"], extra["pairs"], strict=True)
            ):
                assert len(add["centers"]) == len(add["half_sizes"]) == 1
                pair = [
                    dict(
                        xy_m=s["xy_m"] + add["centers"],
                        half_extents_m=s["half_extents_m"]
                        + [[*add["half_sizes"][0], row["height_m"] / 2]],
                    )
                    for s in specs
                ]
                displays.append(pair)
                ss = [
                    signature(
                        (np.abs(im.astype(np.int16) - z["empty"]).max(-1) > 10) & keep
                    )
                    for im in hist[-1, i]
                ]
                assert [x[0] for x in ss] == [4, 5] and ss[0][1:] == ss[1][1:]
                signatures.append(list(ss[0][1:3]))
            np.savez_compressed(
                out / f"{sid}.npz",
                frames=hist[-1],
                **{k: z[k] for k in ("empty", "ring", "box", "hopper")},
            )
        rows.append(
            dict(
                seed=sid,
                displays=displays,
                signatures=signatures,
                height_m=row["height_m"],
            )
        )
    (out / "manifest.json").write_text(json.dumps(dict(rows=rows)) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("family")
    p.add_argument("cell", type=int)
    run(**vars(p.parse_args()))
