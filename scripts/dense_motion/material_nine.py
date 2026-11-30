"""Match a single eight-stock rectangle to two nine-stock squares at unchanged area and perimeter."""

import argparse
from collections import Counter
from pathlib import Path
import json

import numpy as np
import torch
from scipy.ndimage import label
from dense_motion.data import window
from dense_motion.evaluate import load, partition
from dense_motion.invariance_pack import hidden
from dense_motion.profile_transfer import matched
from inventory_material.exact import render_stocks
from inventory_static.render import Reject, box_tokens, hopper_px, positions, scene
from inventory_static.model import read, sha
from motion_affinity.terminal_confirm import FrozenModels
from motion_grouping.analyze import describe


def signature(mask):
    p = np.pad(mask, 1).astype(np.int16)
    return int(mask.sum()), int(sum(abs(np.diff(p, axis=k)).sum() for k in (0, 1)))


def verify_scene(base, parts, empty, keep, shape="box"):
    ims = render_stocks(
        base,
        0.018,
        [parts] + [parts[:i] + parts[i + 1 :] for i in range(len(parts))],
        shape,
    )[0]
    masks = abs(ims[0].astype(np.int16) - ims[1:]).max(-1) > 10
    full = abs(ims[0].astype(np.int16) - empty).max(-1) > 10
    if (
        (masks.sum((1, 2)) < 12).any()
        or (masks & ~keep).any()
        or (masks.sum(0) > 1).any()
        or not np.array_equal(full, masks.any(0))
        or label(full, np.ones((3, 3)))[1] != len(parts)
    ):
        raise Reject("full-scene visibility")
    return ims[0], masks, signature(full)


def make(sid, c, rank):
    rng = np.random.default_rng(sid)
    b = scene(sid, c)
    green = rank % 2 == 1
    color = (0.26, 0.90, 0.55, 1.0) if green else (0.95, 0.54, 0.12, 1.0)
    b = b.model_copy(
        update={"objects": [o.model_copy(update={"color": color}) for o in b.objects]}
    )
    box = box_tokens(b)
    hopper, ring = hopper_px(b, 128, 8)
    info = dict(box=box, hopper=hopper, ring=ring)
    keep = window(info)
    t = rng.uniform(0.0105, 0.015)
    parent = t * np.array((2 + np.sqrt(2.0), 2 - np.sqrt(2.0)))
    if (rank // 2 + c) % 2:
        parent = parent[::-1]
    daughter = np.full(2, t)
    rest = rng.uniform(0.010, 0.017, (4, 2))
    dims = np.vstack([parent[::-1], daughter, daughter, rest, parent, daughter])
    bounds = np.linalg.norm(dims, axis=1)
    bounds[-2:] += 0.007
    xy = positions(rng, bounds, 0.107, np.array(b.scene.box.inner_size) / 2)
    residents = list(zip(xy[:7], dims[:7], strict=True))
    empty = render_stocks(b, 0.018, [[]], "box")[0][0]
    assert np.isclose(parent.prod(), 2 * daughter.prod()) and np.isclose(
        parent.sum(), 2 * daughter.sum()
    )
    bank = {}
    for n in (1, 2):
        for batch in range(2):
            variants = []
            for j in range(24):
                shift = rng.uniform(-0.006, 0.006, (n, 2))
                variants.append(
                    [
                        (xy[7 + k] + shift[k], parent if n == 1 else daughter)
                        for k in range(n)
                    ]
                )
            images = render_stocks(b, 0.018, variants, "box")[0]
            for parts, im in zip(variants, images, strict=True):
                m = abs(im.astype(np.int16) - empty).max(-1) > 10
                if (m & ~keep).any() or label(m, np.ones((3, 3)))[1] != n:
                    continue
                sig = signature(m)
                if n == 1:
                    bank.setdefault(sig, parts)
                    continue
                if sig not in bank:
                    continue
                before = residents + bank[sig]
                after = residents + parts
                try:
                    x, y, ms = verify_scene(b, before, empty, keep)
                    a, e, ns = verify_scene(b, after, empty, keep)
                except Reject:
                    continue
                if ms != ns or not np.array_equal(y[:7], e[:7]):
                    continue
                sizes = [
                    sum(8 * 0.009 * np.prod(dim) for _, dim in stock)
                    for stock in (before, after)
                ]
                assert np.isclose(*sizes, rtol=1e-13, atol=0)
                return dict(
                    ims=np.stack((x, a)), eight=y, nine=e, empty=empty, **info
                ), dict(seed=sid, green=green, material=sizes, area_perimeter=ms)
    raise Reject("no exact visible signature")


def render(root, c, *, generator=make, stream=382):
    folder = root / f"cell-{c}"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    reject = Counter()
    for rank in range(32):
        for i in range(500):
            sid = stream * 1_000_000 + c * 200_000 + rank * 1000 + i
            try:
                z, r = generator(sid, c, rank)
            except Reject as e:
                reject[str(e)] += 1
                continue
            np.savez_compressed(folder / f"{sid}.npz", **z)
            rows.append(r)
            print("accepted", rank, i, flush=True)
            break
        else:
            raise RuntimeError((rank, reject))
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejected=dict(reject))) + "\n"
    )


@torch.inference_mode()
def score(root, c):
    home = root.parent
    source = home / "stock-invariance"
    assert all(sha(Path(f)) == v for f, v in read(source / "held-lock.json").items())
    model = FrozenModels(home)
    nets = [load(home / "thin-motion", s, "thin") for s in (0, 1)]
    with np.load(source / "results/directions.npz") as z:
        weights = {k: v for k, v in z.items()}
    folder = root / f"cell-{c}"
    out = {}
    for row in read(folder / "manifest.json")["rows"]:
        with np.load(folder / f"{row['seed']}.npz") as z:
            ims = z["ims"]
            truth = [z["eight"], z["nine"]]
            for s, net in enumerate(nets):
                found = [
                    partition(v, window(z))[0]
                    for v in net(torch.from_numpy(ims)).numpy()
                ]
                out.setdefault(f"{s}_complete", []).append(
                    [
                        len(q) == len(t) and matched(q, t).all()
                        for q, t in zip(found, truth, strict=True)
                    ]
                )
                for tag, ms in (("found", found), ("verified", truth)):
                    v = np.stack(
                        [x.sum(0) for x in hidden(ims, z, s, model, regions=ms)]
                    )
                    for arm in ("prior", "move", "resize"):
                        out.setdefault(f"{s}_{arm}_{tag}", []).append(
                            v @ weights[f"{arm}{s}"]
                        )
    np.savez_compressed(root / f"scores-{c}.npz", **out)


def summarize(root):
    out = {}
    gates = {}
    rng = np.random.default_rng(382119)
    for paint, parity in (("orange", 0), ("green", 1)):
        rd = np.concatenate(
            [rng.integers(i * 16, (i + 1) * 16, (10000, 16)) for i in range(4)], axis=1
        )
        for s in (0, 1):
            r = out[f"{s}_{paint}"] = {}
            for a in (
                "complete",
                *(
                    f"{arm}_{mode}"
                    for arm in ("prior", "move", "resize")
                    for mode in ("found", "verified")
                ),
            ):
                x = np.concatenate(
                    [
                        np.load(root / f"scores-{c}.npz")[f"{s}_{a}"][parity::2]
                        for c in range(4)
                    ]
                )
                if a == "complete":
                    r[a] = describe(x.all(1), rd)
                    continue
                delta = x[:, 1] - x[:, 0]
                q = r[a] = dict(
                    mean_delta=describe(delta, rd),
                    increment=describe(abs(delta - 1) < 0.5, rd),
                    absolute=describe((abs(x - [8, 9]) < 0.5).all(1), rd),
                    order=describe((delta > 0) + 0.5 * (delta == 0), rd),
                )
                if a == "resize_found":
                    for k in ("increment", "absolute"):
                        gates[f"{s}_{paint}_{k}"] = q[k][1] > 0.90
    (root / "summary.json").write_text(
        json.dumps(dict(systems=out, gates=gates), indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        summarize(a.root)
    else:
        render(a.root, a.cell)
        score(a.root, a.cell)
