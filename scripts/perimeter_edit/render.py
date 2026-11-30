"""Match both area and boundary increments by lengthening one thin piece or adding a piece."""

from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import io
import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from inventory_static.model import read
from inventory_material.exact import render_stocks, scene
from quantity_material.cues import describe


def create(base, parts, original, empty, keep, rng, *, initial_count=5):
    old = (abs(original.astype(np.int16) - empty).max(-1) > 10) & keep
    assert np.array_equal(render_stocks(base, 0.018, [parts])[0][0], original)
    cc, n = label(old, np.ones((3, 3)))
    assert n == initial_count
    old_counts = describe(old)
    inner = np.array(base.scene.box.inner_size) / 2
    xy = np.array([p for p, d in parts])
    dims = np.array([d for p, d in parts])

    def free(p, d, ignore=-1):
        ok = (abs(xy - p) > dims + d + 0.006).any(1)
        if ignore >= 0:
            ok[ignore] = True
        return ok.all() and (abs(p) + d + 0.004 < inner).all()

    candidates = np.flatnonzero((dims.min(1) >= 0.0025) & (dims.min(1) <= 0.018))
    for target in rng.permutation(candidates):
        point, dim = parts[target]
        axis = int(np.argmax(dim))
        w = dim[1 - axis]
        for attempt in range(16):
            ratio = np.exp(rng.uniform(-1.1, 1.1))
            newdim = w * np.array([1 + ratio, 1 + 1 / ratio])
            if rng.integers(2):
                newdim = newdim[::-1]
            extent = newdim.sum()
            growth = dim.copy()
            growth[axis] += extent
            assert np.isclose(growth.prod() - dim.prod(), newdim.prod()) and np.isclose(
                growth.sum() - dim.sum(), newdim.sum()
            )
            variants = [[], []]
            choices = [[], []]
            # Slide the center only within the interval that preserves the original footprint.
            for fraction in rng.permutation(np.array([-1.0, -0.5, 0, 0.5, 1.0])):
                center = point.copy()
                center[axis] += fraction * extent
                if free(center, growth, target):
                    stock = list(parts)
                    stock[target] = (center, growth)
                    variants[0].append(stock)
                    choices[0].append(center)
            if not variants[0]:
                continue
            for _ in range(128):
                pos = rng.uniform(-inner + newdim + 0.006, inner - newdim - 0.006)
                if free(pos, newdim):
                    variants[1].append(parts + [(pos, newdim)])
                    choices[1].append(pos)
                if len(variants[1]) == 18:
                    break
            if not variants[1]:
                continue
            valid = [{}, {}]
            for arm, stocks in enumerate(variants):
                imgs = render_stocks(base, 0.018, stocks)[0]
                for im, where in zip(imgs, choices[arm], strict=True):
                    delta = abs(im.astype(np.int16) - original).max(-1) > 10
                    mask = (abs(im.astype(np.int16) - empty).max(-1) > 10) & keep
                    if (delta & ~keep).any() or (old & ~mask).any():
                        continue
                    seg, k = label(mask, np.ones((3, 3)))
                    insert = mask & ~old
                    owners = np.unique(seg[insert])
                    if k != initial_count + arm or len(owners) != 1:
                        continue
                    prev = np.unique(cc[seg == owners[0]])
                    prev = prev[prev != 0]
                    if len(prev) != 1 - arm:
                        continue
                    key = tuple(map(int, describe(mask) - old_counts))
                    if key[0] >= 8:
                        valid[arm][key] = (im, where)
            common = sorted(valid[0].keys() & valid[1].keys())
            if common:
                key = common[rng.integers(len(common))]
                g, gp = valid[0][key]
                a, ap = valid[1][key]
                return np.stack((original, g, a)), dict(
                    target=int(target),
                    old_dims=dim.tolist(),
                    grown_dims=growth.tolist(),
                    new_dims=newdim.tolist(),
                    grown_center=gp.tolist(),
                    added_center=ap.tolist(),
                    area_px=key[0],
                    perimeter_px=key[1],
                )
    return None


def candidate(task):
    cell, fam, ext, book, edits = task
    rejected = Counter()
    sid = book["seed"]
    assert sid == edits["seed"]
    rng = np.random.default_rng([sid, 236051])
    base = scene(sid, cell)
    with np.load(ext / f"{sid}.npz") as z:
        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
        trials = []
        for role in (0, 1):
            off = 2 - role
            for idx in rng.permutation(5):
                stock = book["displays"][idx][role]
                extra = edits["pairs"][idx]
                parts = list(
                    zip(
                        np.array(stock["xy_m"]),
                        np.array(stock["half_extents_m"])[:, :2],
                        strict=True,
                    )
                )
                parts.extend(
                    zip(
                        np.array(extra["centers"][:off]),
                        np.array(extra["half_sizes"][:off]),
                        strict=True,
                    )
                )
                found = create(
                    base,
                    parts,
                    z["frames"][off, idx, role],
                    z["empty"],
                    keep,
                    rng,
                )
                if found is not None:
                    img, meta = found
                    trials.append((img, dict(index=int(idx), role=role, **meta)))
                    break
                rejected["stock"] += 1
        if len(trials) < 2:
            rejected["layout"] += 1
            return None, None, rejected
        blob = io.BytesIO()
        np.savez_compressed(
            blob,
            frames=np.stack([v[0] for v in trials]),
            **{k: z[k] for k in ("box", "empty", "ring", "hopper")},
        )
    return (
        dict(seed=sid, family=fam, trials=[v[1] for v in trials]),
        blob.getvalue(),
        rejected,
    )


def run(source, dest, cell, count):
    folder = dest / f"cell-{cell}"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    rejected = Counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fam in ("dominant", "dispersed"):
            src = source / "source" / fam / f"cell-{cell}"
            ext = source / "test" / fam / f"cell-{cell}"
            pairs = zip(
                read(src / "manifest.json")["rows"],
                read(ext / "manifest.json")["rows"],
                strict=True,
            )
            accepted = 0
            while accepted < count:
                batch = list(islice(pairs, 4))
                if not batch:
                    raise RuntimeError(
                        f"incomplete {fam} cell {cell}: {accepted}/{count}"
                    )
                for row, blob, misses in pool.map(
                    candidate, [(cell, fam, ext, book, edits) for book, edits in batch]
                ):
                    rejected.update(misses)
                    if row is None:
                        continue
                    (folder / f"{row['seed']}.npz").write_bytes(blob)
                    rows.append(row)
                    accepted += 1
                    if accepted == count:
                        break
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejected=rejected))
    )
    print(cell, len(rows), rejected, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "dest"):
        p.add_argument(k, type=Path)
    for k in ("cell", "count"):
        p.add_argument(k, type=int)
    run(**vars(p.parse_args()))
