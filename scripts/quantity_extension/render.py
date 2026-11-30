"""Extend both members of a material-matched pair by the same one or two visible parts."""

import argparse, json
from pathlib import Path
import numpy as np
from scipy.ndimage import find_objects, label
from inventory_material.exact import render_stocks, scene
from inventory_static.render import Reject


def signature(fg):
    cc, n = label(fg, np.ones((3, 3)))
    areas = np.bincount(cc.ravel())[1:]
    spans = [[sl.stop - sl.start for sl in box] for box in find_objects(cc)]
    p = np.pad(fg, 1)
    return (
        n,
        int(areas.sum()),
        int(sum(np.diff(p, axis=i).sum() for i in (0, 1))),
        int(areas.min()),
        int(areas.max()),
        max(max(h, w) / min(h, w) for h, w in spans),
    )


def extend(base, parts, original, blank, keep, rng, additions=2):
    baseline = render_stocks(base, 0.018, parts)[0]
    assert np.array_equal(baseline, original)
    original_fg = abs(original.astype(np.int16) - blank).max(-1) > 10
    area = lambda ps: sum(4 * np.prod(d) for _, d in ps)
    assert np.isclose(area(parts[0]), area(parts[1]), rtol=1e-9)
    inner = np.array(base.scene.box.inner_size) / 2
    histories = [original]
    pixels = []
    staged = []
    attempts = []
    for step in range(1, additions + 1):
        occupied = [p for family in parts for p in family] + staged
        xy = np.array([p for p, _ in occupied])
        hw = np.array([d for _, d in occupied])
        for tries in range(1, 251):
            radius = rng.uniform(0.010, 0.018)
            ratio = rng.uniform(0.55, 1.8)
            dims = radius * np.array([np.sqrt(ratio), 1 / np.sqrt(ratio)])
            limit = np.minimum(inner - dims - 0.008, 0.108)
            point = rng.uniform(-limit, limit)
            if not (np.abs(xy - point) > hw + dims + 0.008).any(1).all():
                continue
            added = staged + [(point, dims)]
            imgs = render_stocks(base, 0.018, [ps + added for ps in parts])[0]
            fg = abs(imgs.astype(np.int16) - blank).max(-1) > 10
            diff = abs(imgs.astype(np.int16) - histories[-1]).max(-1) > 10
            if (
                not np.array_equal(diff[0], diff[1])
                or (diff & ~keep).any()
                or diff[0].sum() < 8
            ):
                continue
            if not np.array_equal(
                fg, original_fg | np.logical_or.reduce(pixels + [diff[0]])
            ):
                continue
            if not np.array_equal(imgs[0][diff[0]], imgs[1][diff[0]]):
                continue
            sig = [signature(mask & keep) for mask in fg]
            if [s[0] for s in sig] != [3 + step, 4 + step] or sig[0][1:] != sig[1][1:]:
                continue
            assert np.isclose(area(parts[0] + added), area(parts[1] + added), rtol=1e-9)
            histories.append(imgs)
            staged = added
            pixels.append(diff[0])
            attempts.append(tries)
            break
        else:
            raise Reject("no paired visible addition")
    return np.stack(histories), dict(
        centers=[p.tolist() for p, _ in staged],
        half_sizes=[d.tolist() for _, d in staged],
        added_pixels=[int(x.sum()) for x in pixels],
        draws=attempts,
    )


def run(source, dest, cell, limit, additions=2):
    folder = source / f"cell-{cell}"
    out = dest / f"cell-{cell}"
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((folder / "manifest.json").read_text())["rows"][:limit]
    records = []
    for row in rows:
        seed = row["seed"]
        base = scene(seed, cell)
        rng = np.random.default_rng(77281 + seed)
        samples = []
        meta = []
        with np.load(folder / f"{seed}.npz") as z:
            keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
            for pair, orig in zip(row["displays"], z["frames"], strict=True):
                parts = [
                    list(
                        zip(
                            np.array(v["xy_m"]),
                            np.array(v["half_extents_m"])[:, :2],
                            strict=True,
                        )
                    )
                    for v in pair
                ]
                for attempt in range(24):
                    try:
                        imgs, stats = extend(
                            base, parts, orig, z["empty"], keep, rng, additions
                        )
                    except Reject:
                        continue
                    stats["placement_restarts"] = attempt
                    break
                else:
                    raise Reject(f"failed to extend layout {seed}, pair {len(meta)}")
                samples.append(imgs)
                meta.append(stats)
            np.savez_compressed(
                out / f"{seed}.npz",
                frames=np.stack(samples, axis=1),
                **{k: z[k] for k in ("box", "hopper", "ring", "empty")},
            )
        records.append(dict(seed=seed, pairs=meta))
    assert len(records) == limit
    (out / "manifest.json").write_text(json.dumps(dict(rows=records)))
    print(cell, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "dest"):
        p.add_argument(k, type=Path)
    for k in ("cell", "limit"):
        p.add_argument(k, type=int)
    p.add_argument("--additions", type=int, choices=(1, 2, 3), default=2)
    run(**vars(p.parse_args()))
