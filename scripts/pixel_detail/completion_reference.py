"""Sensitivity to a focal removal mask measured under the actual paint in each picture."""

import argparse
import json
from pathlib import Path
import numpy as np
from instance_discovery.detect import match
from inventory_material.exact import render_stocks
from inventory_static.model import read
from motion_grouping.footprints import difference
from palette_transfer.components import masks
from palette_transfer.render import settings
from pixel_detail.completion_data import load_detectors, maps
from pixel_detail.completion_eval import load_head
from pixel_detail.completion_six import completed_regions
from small_piece.thin_start import start


def render(panel, cell):
    geometry = read(panel / "geometry" / f"cell-{cell}" / "manifest.json")["rows"]
    source = panel / "scenes" / f"cell-{cell}"
    dest = panel / "reference" / f"cell-{cell}"
    dest.mkdir(exist_ok=True, parents=True)
    summary = read(source / "manifest.json")
    for row, info in zip(geometry, summary, strict=True):
        sid = row["seed"]
        assert sid == info["seed"]
        physical, _, _ = start(sid, cell, 6, row["near"])
        base, xy, large, thin = physical
        with np.load(source / f"{sid}.npz") as z:
            visible = []
            for t, tray in enumerate((base, settings(base, sid)[2])):
                for i, dims in enumerate((large, thin)):
                    without = render_stocks(
                        tray, 0.018, [list(zip(xy, dims, strict=True))[:-1]]
                    )[0][0]
                    for c in range(4):
                        m = difference(z["frames"][t, i, c], without)
                        old = z["objects"][i, -1]
                        assert (m & old).sum() / (m | old).sum() == info["removal_iou"][
                            t
                        ][i][c]
                        assert not (m & z["objects"][i, :-1].any(0)).any()
                        visible.append(m)
            np.savez_compressed(dest / f"{sid}.npz", visible=visible)


def score(root, bank, seed):
    panel = root / str(bank)
    nets = load_detectors(root.parent, seed)
    heads = {"appearance": load_head(root / "results", seed, "appearance")}
    archive = np.load(panel / f"completion-{seed}.npz")
    rows = []
    for src in sorted((panel / "scenes").glob("cell-*/manifest.json")):
        for row in read(src):
            sid = row["seed"]
            assert sid == archive["ids"][len(rows)]
            with (
                np.load(src.parent / f"{sid}.npz") as z,
                np.load(panel / "reference" / src.parent.name / f"{sid}.npz") as ref,
            ):
                imgs = z["frames"].reshape(-1, 128, 128, 3)
                # Reproduce the original batch, including blanks, to preserve numerical identity.
                p = maps(np.concatenate((imgs, z["blanks"])), z, nets)
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                results = []
                for i, img in enumerate(imgs):
                    truth = z["objects"][(i // 4) % 2]
                    new = truth.copy()
                    new[-1] = ref["visible"][i]
                    n, r = [
                        masks((p[k][i] >= 0.5) & keep, True) for k in ("neutral", "rgb")
                    ]
                    sys = completed_regions(img, keep, p["rgb"][i], n, r, heads)
                    metrics = []
                    for mode in ("frozen", "appearance"):
                        regs = sys[mode]

                        def measure(tr):
                            return (
                                match(regs, tr[-1:]),
                                int(match(regs, tr) == len(regs) == 6),
                            )

                        assert tuple(archive[mode][len(rows), i, :2]) == measure(truth)
                        metrics.append(measure(new))
                    results.append(metrics)
                rows.append(results)
    np.savez_compressed(panel / f"visible-{seed}.npz", ids=archive["ids"], metrics=rows)


def analyze(root):
    rng = np.random.default_rng(316237)
    draw = np.concatenate(
        [rng.integers(64 * c, 64 * (c + 1), (10000, 64)) for c in range(4)], axis=1
    )
    from motion_grouping.analyze import describe

    summary = {}
    for s in (0, 1):
        parts = []
        for bank in (316, 317):
            with np.load(root / str(bank) / f"visible-{s}.npz") as z:
                parts.append(z["metrics"].reshape(4, 32, 16, 2, 2))
        a = np.concatenate(parts, axis=1).reshape(256, 16, 2, 2)
        summary[s] = dict(
            original_thin_orange_focal=describe(a[:, 4, 1, 0], draw),
            change=describe(a[:, 4, 1, 0] - a[:, 4, 0, 0], draw),
            original_thin_orange_complete=describe(a[:, 4, 1, 1], draw),
            thin_complete=[
                describe(a[:, i, 1, 1], draw) for i in (*range(4, 8), *range(12, 16))
            ],
        )
    (root / "reference-summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--bank", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is not None:
        render(a.root / str(a.bank), a.cell)
    elif a.seed is not None:
        score(a.root, a.bank, a.seed)
    else:
        analyze(a.root)
