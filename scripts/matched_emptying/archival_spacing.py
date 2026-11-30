"""Re-render same-distance near and far translations of one actual archived piece."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from inventory_material.exact import render_stocks, scene
from inventory_static.model import read, sha
from inventory_static.render import Reject
from matched_emptying.neighbors import neighbor_gap
from palette_transfer.components import masks


def alter(base, parts, orig, blank, keep, rng):
    red = render_stocks(
        base, 0.018, [parts] + [parts[:i] + parts[i + 1 :] for i in range(len(parts))]
    )[0]
    assert np.array_equal(red[0][keep], orig[keep])
    ref = (np.abs(red[0].astype(np.int16) - red[1:]).max(-1) > 10) & keep
    if ref.sum(0).max() > 1 or not np.array_equal(
        ref.any(0), (np.abs(orig.astype(np.int16) - blank).max(-1) > 10) & keep
    ):
        raise Reject("ambiguous removal reference")
    gap, i, j = neighbor_gap(ref)
    if gap > 3:
        raise Reject("original gap above three")
    if (ref[j].sum(), j) < (ref[i].sum(), i):
        i, j = j, i
    xy, dim = parts[i]
    other_masks = np.delete(ref, i, axis=0)
    stationary = other_masks.any(0)
    other_image = red[1 + i]
    dist = distance_transform_edt(~stationary)
    to_neighbor = distance_transform_edt(~ref[j])
    inner = np.array(base.scene.box.inner_size) / 2
    for radius in (0.024, 0.036, 0.050):
        angles = rng.permutation(np.arange(32)) * np.pi / 16
        pos = xy + radius * np.c_[np.cos(angles), np.sin(angles)]
        possible = []
        for pt in pos:
            if (np.abs(pt) + dim + 0.002 >= inner).any():
                continue
            if any(
                not (np.abs(pt - q) > dim + d + 0.0005).any()
                for k, (q, d) in enumerate(parts)
                if k != i
            ):
                continue
            copy = parts.copy()
            copy[i] = (pt, dim)
            possible.append(copy)
        if not possible:
            continue
        ims = render_stocks(base, 0.018, possible)[0]
        choices = {}
        for im, stock in zip(ims, possible, strict=True):
            m = np.abs(im.astype(np.int16) - other_image).max(-1) > 10
            fg = (np.abs(im.astype(np.int16) - blank).max(-1) > 10) & keep
            if (
                not m.any()
                or (m & ~keep).any()
                or (m & stationary).any()
                or not np.array_equal(fg, stationary | m)
            ):
                continue
            if abs(int(m.sum()) - int(ref[i].sum())) > max(3, 0.1 * ref[i].sum()):
                continue
            if not np.array_equal(im[stationary], orig[stationary]):
                continue
            if len(masks(fg, False)) != len(parts):
                continue
            gap_now = float(dist[m].min())
            original_neighbor = float(to_neighbor[m].min())
            name = (
                "near"
                if gap_now == original_neighbor and gap_now <= 3
                else "far" if gap_now >= 6 else None
            )
            if name and name not in choices:
                tr = ref.copy()
                tr[i] = m
                choices[name] = (im, tr, gap_now, stock[i][0].tolist())
        if len(choices) == 2:
            near, far = (choices[k] for k in ("near", "far"))
            return dict(
                frames=np.stack([orig, near[0], far[0]]),
                truth=np.stack([ref, near[1], far[1]]),
            ), dict(focal=i, neighbor=j, gaps=[gap, near[2], far[2]], travel=radius)
    raise Reject("no matched translations")


def run(root, cell):
    home = root.parent
    archive = home / "conservation-confirm"
    folder = archive / "qualified" / f"cell-{cell}"
    dest = root / f"cell-{cell}"
    dest.mkdir(exist_ok=True, parents=True)
    info = sorted(read(archive / "trace-input/rows.json"))
    book = {r["seed"]: r for r in read(folder / "manifest.json")["rows"]}
    lock = read(Path("scripts/visible_reservoir/edit-lock.json"))
    rows = []
    reject = Counter()
    for idx, (c, rank, fam, sid) in enumerate(info):
        if c != cell:
            continue
        entry = book[sid]
        base = scene(sid, cell)
        src = Path(entry["source"])
        meta = next(
            r
            for r in read(src / "source" / fam / f"cell-{cell}/manifest.json")["rows"]
            if r["seed"] == sid
        )
        more = next(
            r
            for r in read(src / "test" / fam / f"cell-{cell}/manifest.json")["rows"]
            if r["seed"] == sid
        )
        path = archive / "trace-input" / f"{sid}.npz"
        assert sha(path) == lock[path.name]
        with np.load(path) as z:
            keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
            for t in entry["trials"]:
                role, j = t["role"], t["index"]
                b = meta["displays"][j][role]
                ext = more["pairs"][j]
                parts = list(
                    zip(
                        np.array(b["xy_m"]),
                        np.array(b["half_extents_m"])[:, :2],
                        strict=True,
                    )
                ) + list(
                    zip(
                        np.array(ext["centers"][: 2 - role]),
                        np.array(ext["half_sizes"][: 2 - role]),
                        strict=True,
                    )
                )
                assert len(parts) == 5
                for k in (1, 2):
                    stock = parts.copy()
                    if k == 1:
                        stock[t["target"]] = (
                            np.array(t["grown_center"]),
                            np.array(t["grown_dims"]),
                        )
                    else:
                        stock.append(
                            (np.array(t["added_center"]), np.array(t["new_dims"]))
                        )
                    try:
                        data, summary = alter(
                            base,
                            stock,
                            z["query"][role, k],
                            z["empty"],
                            keep,
                            np.random.default_rng([sid, role, k, 355811]),
                        )
                    except Reject as ex:
                        reject[str(ex)] += 1
                        continue
                    name = f"{sid}-{role}-{k}.npz"
                    np.savez_compressed(
                        dest / name,
                        **data,
                        **{key: z[key] for key in ("empty", "hopper", "box", "ring")},
                    )
                    rows.append(
                        dict(idx=idx, seed=sid, role=role, edit=k, file=name, **summary)
                    )
    assert len(rows) + sum(reject.values()) == 128
    (dest / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejected=reject)) + "\n"
    )
    print(cell, len(rows), reject, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int)
    run(**vars(p.parse_args()))
