"""Rerender three near-endpoint poses while keeping original motion labels and clip identity."""

from pathlib import Path
import argparse, json
import numpy as np
from scipy.ndimage import label
from cylinder_spacing.render import geometry
from inventory_material.exact import render_stocks
from motion_grouping.footprints import difference


def run(source, dest, cell):
    src = source / f"cell-{cell}"
    folder = dest / f"cell-{cell}"
    folder.mkdir(exist_ok=True, parents=True)
    rows = json.loads((src / "manifest.json").read_text())["rows"]
    out = []
    for row in rows:
        seed, n = row["seed"], row["objects"]
        base, xy, _, rad, _ = geometry(seed, cell, n)
        parts = [(p, np.repeat(rr, 2)) for p, rr in zip(xy, rad, strict=True)]
        tracks = np.array(row["paths"])
        with np.load(src / f"{seed}.npz") as z:
            original = z["clips"]
            truth = z["reference"]
            new = []
            spans = []
            keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
            for i in range(n):
                states = []
                for xy_delta in list(tracks[i, [0, 3]]) + list(tracks[i, 1:4] * 0.25):
                    layout = parts.copy()
                    layout[i] = (xy[i] + xy_delta, parts[i][1])
                    states.append(layout)
                ims = render_stocks(
                    base, 0.018, states + [parts[:i] + parts[i + 1 :]], "cylinder"
                )[0]
                assert np.array_equal(ims[:2], original[i, [0, 3]])
                stationary = ims[-1]
                masks = difference(ims[:-1], stationary) & keep
                for im, m in zip(ims[:-1], masks, strict=True):
                    fg = difference(im, z["empty"]) & keep
                    assert (
                        np.array_equal(fg, m | np.delete(truth, i, axis=0).any(0))
                        and label(fg, np.ones((3, 3)))[1] == n
                    )
                cent = [np.argwhere(m).mean(0) for m in masks]
                spans.append(
                    [
                        np.linalg.norm(cent[1] - cent[0]),
                        np.linalg.norm(cent[-1] - cent[0]),
                    ]
                )
                new.append(ims[2:5])
        span = np.array(spans)
        assert ((span[:, 1] > 0) & (span[:, 1] < span[:, 0])).all()
        np.savez_compressed(folder / f"{seed}.npz", short=np.stack(new))
        out.append(dict(seed=seed, n=n, span=spans))
    (folder / "manifest.json").write_text(json.dumps(out))
    print(cell, len(out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("cell", type=int)
    run(**vars(p.parse_args()))
