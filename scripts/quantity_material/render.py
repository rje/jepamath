"""Give a five-piece scene equal increments of material by adding or enlarging a piece."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from inventory_material.exact import render_stocks, scene
from inventory_static.model import read
from inventory_static.render import Reject


def make(base, original, parts, target, blank, keep, rng):
    old = (abs(original.astype(np.int16) - blank).max(-1) > 10) & keep
    cc, count = label(old, np.ones((3, 3)))
    assert count == len(parts) == 5 and np.array_equal(
        render_stocks(base, 0.018, [parts])[0][0], original
    )
    centers = np.array([p for p, d in parts])
    dims = np.array([d for p, d in parts])
    inner = np.array(base.scene.box.inner_size) / 2
    center, extent = parts[target]

    def separated(point, box, ignore=None):
        clear = (abs(centers - point) > dims + box + 0.006).any(1)
        if ignore is not None:
            clear[ignore] = True
        return clear.all() and (abs(point) + box + 0.005 < inner).all()

    for attempt in range(24):
        material = rng.uniform(0.010, 0.016) ** 2
        sets = [[], []]
        for j in range(42):
            lo = np.log(extent[0])
            hi = np.log((extent.prod() + material) / extent[1])
            x = np.exp(rng.uniform(lo, hi))
            larger = np.array([x, (extent.prod() + material) / x])
            if separated(center, larger, target):
                grown = list(parts)
                grown[target] = (center, larger)
                sets[0].append(grown)
            ratio = rng.uniform(0.65, 1.55)
            size = np.sqrt(material) * np.array([np.sqrt(ratio), 1 / np.sqrt(ratio)])
            pos = rng.uniform(-inner + size + 0.006, inner - size - 0.006)
            if separated(pos, size):
                sets[1].append(parts + [(pos, size)])
            if min(map(len, sets)) >= 10:
                break
        if min(map(len, sets)) == 0:
            continue
        valid = [{}, {}]
        for arm, variants in enumerate(sets):
            imgs = render_stocks(base, 0.018, variants)[0]
            for stock, img in zip(variants, imgs, strict=True):
                mask = (abs(img.astype(np.int16) - blank).max(-1) > 10) & keep
                change = abs(img.astype(np.int16) - original).max(-1) > 10
                if (change & ~keep).any() or (old & ~mask).any():
                    continue
                new_cc, n = label(mask, np.ones((3, 3)))
                extra = mask & ~old
                pixels = int(extra.sum())
                if pixels < 8 or n != 5 + arm:
                    continue
                owners = np.unique(new_cc[extra])
                if len(owners) != 1:
                    continue
                intersection = np.unique(cc[new_cc == owners[0]])
                intersection = intersection[intersection != 0]
                if len(intersection) != 1 - arm:
                    continue
                assert np.isclose(
                    sum(np.prod(d) for _, d in stock) - dims.prod(1).sum(),
                    material,
                    rtol=1e-8,
                    atol=1e-12,
                )
                valid[arm][pixels] = (img, stock)
        both = sorted(valid[0].keys() & valid[1].keys())
        if both:
            key = both[int(rng.integers(len(both)))]
            grown, gs = valid[0][key]
            added, add = valid[1][key]
            stats = dict(
                pixels=key,
                added_volume_m3=float(4 * material * 0.018),
                attempt=attempt + 1,
                changed_center=center.tolist(),
                grown_dims=gs[target][1].tolist(),
                added_center=add[-1][0].tolist(),
                added_dims=add[-1][1].tolist(),
            )
            return np.stack((original, grown, added)), stats
    raise Reject("area match")


def run(source, dest, cell, count):
    folder = dest / f"cell-{cell}"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    miss = Counter()
    for family in ("dominant", "dispersed"):
        key = f"cell-{cell}"
        raw = source / "source" / family / key
        extended = source / "test" / family / key
        books = read(raw / "manifest.json")["rows"]
        ext = read(extended / "manifest.json")["rows"]
        for rec, variant in zip(books, ext, strict=True):
            seed = rec["seed"]
            assert seed == variant["seed"]
            rng = np.random.default_rng([seed, 23051])
            base = scene(seed, cell)
            trials = []
            with np.load(extended / f"{seed}.npz") as z:
                empty = z["empty"]
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                for role in (0, 1):
                    offset = 2 - role
                    for stock in rng.permutation(5):
                        pair = rec["displays"][stock][role]
                        extra = variant["pairs"][stock]
                        parts = list(
                            zip(
                                np.array(pair["xy_m"]),
                                np.array(pair["half_extents_m"])[:, :2],
                                strict=True,
                            )
                        )
                        target = len(parts)
                        parts.extend(
                            zip(
                                np.array(extra["centers"][:offset]),
                                np.array(extra["half_sizes"][:offset]),
                                strict=True,
                            )
                        )
                        try:
                            frames, stats = make(
                                base,
                                z["frames"][offset, stock, role],
                                parts,
                                target,
                                empty,
                                keep,
                                rng,
                            )
                        except Reject as e:
                            miss[str(e)] += 1
                            continue
                        trials.append(
                            (frames, dict(role=role, index=int(stock), **stats))
                        )
                        break
                if len(trials) < 2:
                    miss["incomplete layout"] += 1
                    continue
                np.savez_compressed(
                    folder / f"{seed}.npz",
                    frames=np.stack([v[0] for v in trials]),
                    **{k: z[k] for k in ("empty", "box", "hopper", "ring")},
                )
            rows.append(dict(seed=seed, family=family, trials=[v[1] for v in trials]))
            if sum(r["family"] == family for r in rows) == count:
                break
        assert sum(r["family"] == family for r in rows) == count
    (folder / "manifest.json").write_text(json.dumps(dict(rows=rows, rejected=miss)))
    print(cell, len(rows), miss, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "dest"):
        p.add_argument(k, type=Path)
    for k in ("cell", "count"):
        p.add_argument(k, type=int)
    run(**vars(p.parse_args()))
