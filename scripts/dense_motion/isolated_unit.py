"""Measure a single piece in isolation and in its original nine-piece context."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from appearance.frames import view
from dense_motion.stock_range import physical_parts
from instance_discovery.detect import frame_grid
from inventory_material.exact import render_stocks
from inventory_static.model import read
from learned_contributions.evaluate import draws
from motion_affinity.terminal_confirm import FrozenModels
from motion_grouping.analyze import describe
from set_comparison.train import region_features


@torch.inference_mode()
def cache(root, c):
    home = root.parent
    frozen = FrozenModels(home)
    units = read(home / "terminal-confirm/screen.json")["units"]
    data = {}
    for paint, study in (("orange", "stock-range"), ("green", "stock-range-green")):
        folder = home / study / f"cell-{c}"
        with np.load(home / study / f"result-{c}.npz") as src:
            verified = [src[f"{s}_verified"][:, -1] for s in (0, 1)]
        for i, row in enumerate(read(folder / "manifest.json")["rows"]):
            sid, shape = row["seed"], row["shape"]
            base, parts = physical_parts(sid, c, shape, green=paint == "green")
            singles = render_stocks(base, 0.018, [[p] for p in parts], shape)[0]
            with np.load(folder / f"{sid}.npz") as z:
                masks = z["masks"]
                assert np.array_equal(
                    abs(singles.astype(np.int16) - z["ims"][0]).max(-1) > 10, masks
                )
                pictures = np.concatenate([singles, z["ims"][-1:]])
                sets = [m[None] for m in masks] + [masks]
                dist = [
                    float(
                        distance_transform_edt(~np.delete(masks, k, axis=0).any(0))[
                            m
                        ].min()
                    )
                    for k, m in enumerate(masks)
                ]
                data.setdefault(paint + "_gap", []).append(dist)
                for s in (0, 1):
                    grid = frame_grid(view(pictures, "gray"), z, frozen.nets[s][0])
                    head = frozen.heads[s]
                    vals = [
                        (
                            head.proj(head.object_net(v) - head.origin)[:, 0].double()
                            / units[str(s)]
                        ).numpy()
                        for v in region_features(grid, sets)
                    ]
                    alone, together = np.concatenate(vals[:9]), vals[9]
                    np.testing.assert_allclose(
                        together.sum(), verified[s][i], atol=1e-5
                    )
                    data.setdefault(f"{paint}_{s}", []).append(
                        np.stack((alone, together), axis=1)
                    )
    np.savez_compressed(root / f"trace-{c}.npz", **data)


def summary(root):
    rd = draws(4, 32, 376119)
    data = {}
    for c in range(4):
        with np.load(root / f"trace-{c}.npz") as z:
            for k, v in z.items():
                data.setdefault(k, []).append(v)
    a = {k: np.concatenate(v) for k, v in data.items()}
    output = {}
    for s in (0, 1):
        cell = output[s] = {}
        terms = {}
        for p in ("orange", "green"):
            si, tg = a[f"{p}_{s}"].transpose(2, 0, 1)
            delta = tg - si
            terms[p] = np.column_stack(((si - 1).sum(1), delta.sum(1)))
            t = terms[p]
            q = cell[p] = dict(
                isolated_excess=describe(t[:, 0], rd),
                context=describe(t[:, 1], rd),
                total_bias=describe(t.sum(1), rd),
                abs_context_q50_q90=np.quantile(abs(delta), [0.5, 0.9]).tolist(),
            )
            gap = a[p + "_gap"]
            q["context_by_gap"] = {}
            for k, mask in (("within_3px", gap <= 3), ("over_3px", gap > 3)):
                if mask.any():
                    q["context_by_gap"][k] = dict(
                        n=int(mask.sum()), mean_abs=float(abs(delta[mask]).mean())
                    )
        cell["green_minus_orange"] = {
            k: describe(v, rd)
            for k, v in zip(
                ("isolated_excess", "context"),
                (terms["green"] - terms["orange"]).T,
                strict=True,
            )
        }
    (root / "summary.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        summary(a.root)
    else:
        cache(a.root, a.cell)
