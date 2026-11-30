"""Probe the frozen learned unit over nested, removal-verified pictures with zero to nine pieces."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from appearance.frames import view
from dense_motion.data import window
from dense_motion.evaluate import load, partition
from dense_motion.profile_transfer import matched
from instance_discovery.detect import frame_grid
from inventory_material.exact import render_stocks
from inventory_static.model import read
from inventory_static.render import Reject, box_tokens, hopper_px, positions, scene
from learned_contributions.evaluate import draws
from motion_affinity.terminal_confirm import FrozenModels
from motion_grouping.analyze import describe
from set_comparison.train import region_features


def physical_parts(sid, c, shape, *, green=False, orange=False):
    rng = np.random.default_rng(sid)
    base = scene(sid, c)
    if green or orange:
        color = (0.26, 0.90, 0.55, 1.0) if green else (0.95, 0.54, 0.12, 1.0)
        base = base.model_copy(
            update={
                "objects": [
                    o.model_copy(update={"color": color})
                    for o in base.objects
                ]
            }
        )
    r = rng.uniform(0.011, 0.016, 9)
    aspect = rng.uniform(0.8, 1.25, 9) if shape == "box" else np.ones(9)
    dims = np.stack([r * np.sqrt(aspect), r / np.sqrt(aspect)], 1)
    xy = positions(
        rng,
        np.linalg.norm(dims, axis=1),
        0.105,
        np.asarray(base.scene.box.inner_size) / 2,
    )
    return base, list(zip(xy, dims, strict=True))


def layout(sid, c, shape, *, green=False, orange=False):
    base, parts = physical_parts(sid, c, shape, green=green, orange=orange)
    ims = render_stocks(base, 0.018, [parts[:i] for i in range(10)], shape)[0]
    removed = render_stocks(
        base, 0.018, [parts[:i] + parts[i + 1 :] for i in range(9)], shape
    )[0]
    masks = np.abs(ims[-1].astype(np.int16) - removed).max(-1) > 10
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    info = dict(box=box, hopper=hopper, ring=ring)
    keep = window(info)
    if (
        (masks.sum((1, 2)) < 12).any()
        or (masks.sum(0) > 1).any()
        or (masks & ~keep).any()
    ):
        raise Reject("unresolved individual removal")
    changed = np.abs(ims.astype(np.int16) - ims[0]).max(-1) > 10
    if any(not np.array_equal(ch, masks[:n].any(0)) for n, ch in enumerate(changed)):
        raise Reject("nonlocal change across additions")
    return dict(ims=ims, masks=masks, **info)


def render(root, c):
    folder = root / f"cell-{c}"
    folder.mkdir(exist_ok=True, parents=True)
    rejected = Counter()
    rows = []
    for rank in range(32):
        shape = ("box", "cylinder")[rank % 2]
        for attempt in range(300):
            sid = 376_000_000 + c * 200_000 + rank * 1000 + attempt
            try:
                z = layout(sid, c, shape)
            except Reject as e:
                rejected[str(e)] += 1
                continue
            np.savez_compressed(folder / f"{sid}.npz", **z)
            rows.append(dict(seed=sid, shape=shape))
            break
        else:
            raise RuntimeError((c, rank, rejected))
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejected=dict(rejected))) + "\n"
    )


@torch.inference_mode()
def cache(root, c):
    folder = root / f"cell-{c}"
    m = FrozenModels(root.parent)
    units = read(root.parent / "terminal-confirm/screen.json")["units"]
    obs = {}
    for seed in (0, 1):
        h = load(root.parent / "thin-motion", seed, "thin")
        for row in read(folder / "manifest.json")["rows"]:
            with np.load(folder / f"{row['seed']}.npz") as z:
                ims = z["ims"]
                keep = window(z)
                truth = [z["masks"][:n] for n in range(10)]
                pred = [partition(v, keep)[0] for v in h(torch.from_numpy(ims)).numpy()]
                grid = frame_grid(view(ims, "gray"), z, m.nets[seed][0])
                for a, ms in (("found", pred), ("verified", truth)):
                    vec = region_features(grid, ms)
                    x = pad_sequence(vec, batch_first=True)
                    valid = (
                        torch.arange(x.shape[1])
                        < torch.tensor([len(v) for v in vec])[:, None]
                    )
                    val = (
                        m.heads[seed](x, valid)[:, 0].double().numpy()
                        / units[str(seed)]
                    )
                    obs.setdefault(f"{seed}_{a}", []).append(val)
                complete = [
                    len(p) == len(t) and (not len(t) or matched(p, t).all())
                    for p, t in zip(pred, truth, strict=True)
                ]
                obs.setdefault(f"{seed}_complete", []).append(complete)
                obs.setdefault(f"{seed}_counts", []).append([len(p) for p in pred])
    np.savez_compressed(root / f"result-{c}.npz", **obs)


def summarize(root):
    result = {}
    for s in (0, 1):
        raw = {}
        for c in range(4):
            with np.load(root / f"result-{c}.npz") as z:
                for k in ("found", "verified", "complete", "counts"):
                    raw.setdefault(k, []).append(z[f"{s}_{k}"])
        f, v, m, t = [
            np.concatenate(raw[k]) for k in ("found", "verified", "complete", "counts")
        ]
        stocks = np.arange(10)
        measures = dict(
            complete=m,
            tally=t == stocks,
            quantity=abs(f - stocks) < 0.5,
            verified_quantity=abs(v - stocks) < 0.5,
            increment=abs(np.diff(f) - 1) < 0.5,
            verified_increment=abs(np.diff(v) - 1) < 0.5,
            bias=f - stocks,
            verified_bias=v - stocks,
        )
        groups = result[s] = {}
        for shape, ix in (
            ("all", np.arange(128)),
            ("box", np.arange(0, 128, 2)),
            ("cylinder", np.arange(1, 128, 2)),
        ):
            rd = draws(4, len(ix) // 4, 376119)
            groups[shape] = {
                k: [describe(col, rd) for col in val[ix].T]
                for k, val in measures.items()
            }
        all_stats = groups["all"]
        for k in ("complete", "quantity", "increment"):
            groups[k + "_passes"] = all(x[1] > 0.90 for x in all_stats[k][-3:])
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    p.add_argument("--paired-green", action="store_true")
    a = p.parse_args()
    if a.cell is None:
        summarize(a.root)
    else:
        if a.paired_green:
            src = a.root.parent / "stock-range" / f"cell-{a.cell}"
            dest = a.root / f"cell-{a.cell}"
            dest.mkdir(parents=True, exist_ok=True)
            rows = read(src / "manifest.json")["rows"]
            for row in rows:
                sid = row["seed"]
                assert sid % 2 == 0
                z = layout(sid, a.cell, row["shape"], green=True)
                with np.load(src / f"{sid}.npz") as old:
                    assert np.array_equal(old["ims"][0], z["ims"][0])
                    assert not np.array_equal(old["ims"][-1], z["ims"][-1])
                    for name in ("box", "hopper", "ring"):
                        assert np.array_equal(old[name], z[name])
                np.savez_compressed(dest / f"{sid}.npz", **z)
            (dest / "manifest.json").write_text(json.dumps(dict(rows=rows)) + "\n")
        else:
            render(a.root, a.cell)
        cache(a.root, a.cell)
