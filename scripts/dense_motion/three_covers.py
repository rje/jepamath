"""Three physically covered stocks; revisit observations have matched count-only and site-only marginals."""

import argparse
from collections import Counter
from itertools import product, permutations
from pathlib import Path
import json
import numpy as np
import torch
from dense_motion.data import window
from dense_motion.evaluate import load, partition
from dense_motion.invariance_pack import hidden
from dense_motion.profile_transfer import matched
from inventory_static.model import read
from inventory_static.render import (
    Reject,
    box_tokens,
    hopper_px,
    scene,
    episode,
    RustBackend,
    jepamath_engine,
    downsample,
)
from learned_contributions.evaluate import draws
from motion_affinity.terminal_confirm import FrozenModels
from motion_grouping.analyze import describe

ASSIGN = list(product((1, 2), repeat=3))
SCHEDULES = sorted(set(permutations((1, 1, 2, 2))))


def histories():
    data = []
    for counts, rare, order, total in product(SCHEDULES, range(3), (0, 1), (4, 5)):
        unique = 2 if total == 4 else 1
        other = [j for j in range(3) if j != rare][:: 1 if order == 0 else -1]
        it = iter(other)
        sites = tuple(rare if n == unique else next(it) for n in counts)
        truth = tuple(unique if j == rare else 3 - unique for j in range(3))
        assert (
            sum(truth) == total
            and len(set(sites)) == 3
            and tuple(truth[i] for i in sites) == counts
        )
        data.append((counts, sites, total, truth))
    for key in (lambda x: x[0], lambda x: x[1], lambda x: (x[1][-1], x[0][-1])):
        assert Counter(key(x) for x in data if x[2] == 4) == Counter(
            key(x) for x in data if x[2] == 5
        )
    return data


def build(sid, c, rank, places=3, bare_views=False, shutters=False):
    rng = np.random.default_rng(sid)
    b = scene(sid, c)
    tr = b.scene.box
    if places == 3:
        coords = np.array([[-0.073, -0.054], [0.075, -0.052], [0.001, 0.075]])
        coords += rng.uniform(-0.007, 0.007, (3, 2))
        if (rank // 2) % 2:
            coords[:, 1] *= -1
    elif places == 4:
        coords = np.array(list(product((-0.064, 0.064), (-0.061, 0.061))))
        coords += rng.uniform(-0.007, 0.007, (4, 2))
        coords = rng.permutation(coords)
    else:
        raise ValueError("expected three or four covered groups")
    assignments = list(product((1, 2), repeat=places))
    loose = (0.95, 0.54, 0.12, 1.0) if rank % 2 == 0 else (0.26, 0.90, 0.55, 1.0)
    plate = (0.31, 0.38, 0.43, 1.0)
    shape = ("box", "cylinder")[(rank // 2 + c) % 2]
    rr = rng.uniform(0.0105, 0.0145, places)
    items = []
    for j, center in enumerate(coords):
        shift = np.array([rng.uniform(0.018, 0.022), rng.uniform(-0.003, 0.003)])
        items.append(
            {
                n: [
                    (center + o, rr[j], shape, loose)
                    for o in ([np.zeros(2)] if n == 1 else [-shift, shift])
                ]
                for n in (1, 2)
            }
        )

    max_cull_diff = 0

    def raster(settings, cull, fraction):
        eng = []
        hidden_ids = []
        for counts, opened, omit in settings:
            indexed = [
                (j, v)
                for j, n in enumerate(counts)
                if n or (cull and j not in opened)
                for k, v in enumerate(items[j][1 if cull and j not in opened else n])
                if (j, k) != omit
            ]
            hidden_ids.append(
                [k + 1 for k, (j, _) in enumerate(indexed) if j not in opened]
            )
            objects = [v for _, v in indexed]
            objects.extend(
                (xy, None, "lid", plate)
                for j, xy in enumerate(coords)
                if j not in opened
            )
            if fraction < 1:
                for j in opened:
                    axis = (rank + j + c) % 2
                    sign = 1 if (rank + j) % 3 else -1
                    radii = np.array([0.053, 0.041])
                    pos = coords[j].copy()
                    pos[axis] += sign * fraction * radii[axis]
                    radii[axis] *= (1 - fraction)
                    objects.append((pos, tuple(radii), "lid", plate))
            specs = [(np.array(tr.center) + xy, 0.02, "box") for xy, *_ in objects]
            ep = episode(b, "covered stocks", specs)
            parts = []
            for o, (xy, r, kind, color) in zip(ep.objects, objects, strict=True):
                lid = kind == "lid"
                size = (
                    (*(r if r is not None else (0.053, 0.041)), 0.003)
                    if lid
                    else ((r, r, 0.009) if kind == "box" else (r, 0.009))
                )
                height = tr.wall_thickness + (0.032 if lid else 0.009)
                parts.append(
                    o.model_copy(
                        update=dict(
                            shape="box" if lid else kind,
                            size=size,
                            color=color,
                            start_pos=(*o.start_pos[:2], height),
                        )
                    )
                )
            eng.append(RustBackend(ep.model_copy(update={"objects": parts}), None).eng)
        rgb, ids = jepamath_engine.render_batch(eng)
        if not cull and any(
            np.isin(seg, hidden).any()
            for seg, hidden in zip(ids, hidden_ids, strict=True)
            if hidden
        ):
            raise Reject("covered object visible in depth pass")
        return downsample(rgb, 128)

    def render(settings, fraction=1.):
        nonlocal max_cull_diff
        native = raster(settings, False, fraction)
        if all(len(opened) == places for _, opened, _ in settings):
            return native
        observed = raster(settings, True, fraction)
        delta = int(abs(native.astype(np.int16) - observed).max())
        if delta > 8:
            raise Reject("large hidden-mesh RGB difference")
        max_cull_diff = max(max_cull_diff, delta)
        return observed

    box = box_tokens(b)
    hopper, ring = hopper_px(b, 128, 8)
    info = dict(box=box, hopper=hopper, ring=ring)
    keep = window(info)
    closed = render([(cnt, (), None) for cnt in assignments])
    if not np.all(closed == closed[0]):
        raise Reject("closed RGB reveals contents")
    seen = []
    truth = []
    centers = []
    for j in range(places):
        images = render([(cnt, (j,), None) for cnt in assignments])
        for n in (1, 2):
            sub = images[np.array([a[j] == n for a in assignments])]
            if not np.all(sub == sub[0]):
                raise Reject("hidden site leaks")
            cnt = [1] * places
            cnt[j] = n
            empty = cnt.copy()
            empty[j] = 0
            refs = render(
                [(cnt, (j,), (j, k)) for k in range(n)] + [(empty, (j,), None)]
            )
            m = abs(sub[0].astype(np.int16) - refs[:-1]).max(-1) > 10
            if (
                (m.sum((1, 2)) < 12).any()
                or (m.sum(0) > 1).any()
                or (m & ~keep).any()
                or not np.array_equal(
                    m.any(0), abs(sub[0].astype(np.int16) - refs[-1]).max(-1) > 10
                )
            ):
                raise Reject("unresolved open stock")
            seen.append(sub[0])
            truth.append(np.pad(m, ((0, 2 - n), (0, 0), (0, 0))))
            changed = abs(sub[0].astype(np.int16) - closed[0]).max(-1) > 10
            if not changed.any():
                raise Reject("invisible lifting")
            centers.append(np.mean(np.argwhere(changed), axis=0))
    extra = {}
    if shutters:
        stages = np.empty((2 * places, 4, 128, 128, 3), dtype=np.uint8)
        stages[:, 3] = np.stack(seen)
        for j in range(places):
            for i, fraction in enumerate((0.25, 0.50, 0.75)):
                views = render([(v, (j,), None) for v in assignments], fraction)
                for n in (1, 2):
                    same = views[np.array([v[j] == n for v in assignments])]
                    if not np.all(same == same[0]):
                        raise Reject("unobserved stock leaks during opening")
                    stages[2*j+n-1,i] = same[0]
        extra["stages"] = stages
    if bare_views:
        settings = []
        for site in range(places):
            for n in (1, 2):
                counts = [0] * places
                counts[site] = n
                settings.append((counts, tuple(range(places)), None))
        extra["bare"] = render(settings)
    return dict(
        **extra,
        closed=closed[0],
        glimpses=np.stack(seen),
        truth=np.stack(truth),
        centers=centers,
        cull_rgb_diff=max_cull_diff,
        future=render([(cnt, tuple(range(places)), None) for cnt in assignments]),
        **info,
    )


def remember(values, centers):
    known = []
    last = {}
    route = []
    for value, point in zip(values, centers, strict=True):
        near = [i for i, pos in enumerate(known) if np.linalg.norm(point - pos) <= 12]
        if len(near) > 1:
            return np.nan, []
        if not near:
            near = [len(known)]
            known.append(point)
        last[near[0]] = value
        route.append(near[0])
    return sum(last.values()), route


@torch.inference_mode()
def cache(root, c):
    dest = root / f"cell-{c}"
    dest.mkdir(parents=True, exist_ok=True)
    home = root.parent
    model = FrozenModels(home)
    nets = [load(home / "thin-motion", s, "thin") for s in (0, 1)]
    with np.load(home / "stock-invariance/results/directions.npz") as q:
        w = [q[f"resize{s}"] for s in (0, 1)]
    data = {}
    ids = []
    reject = Counter()
    seq = histories()
    for rank in range(16):
        for attempt in range(500):
            sid = 385_000_000 + c * 200_000 + rank * 1000 + attempt
            try:
                z = build(sid, c, rank)
            except Reject as exc:
                reject[str(exc)] += 1
                continue
            break
        else:
            raise RuntimeError((c, rank, reject))
        ids.append(sid)
        np.savez_compressed(dest / f"{sid}.npz", **z)
        ims = z["glimpses"]
        keep = window(z)
        centers = z["centers"]
        truth = [m[: i % 2 + 1] for i, m in enumerate(z["truth"])]
        for s, net in enumerate(nets):
            ms = [partition(v, keep)[0] for v in net(torch.from_numpy(ims)).numpy()]
            change = abs(ims.astype(np.int16) - z["closed"]).max(-1) > 10
            trimmed = [
                m[(m & ch).sum((1, 2)) >= 0.5 * m.sum((1, 2))]
                for m, ch in zip(ms, change, strict=True)
            ]
            future = (
                np.stack([v.sum(0) for v in hidden(z["future"], z, s, model, net)])
                @ w[s]
            )
            data.setdefault(f"{s}_future", []).append(future)
            for tag, regs in (("whole", ms), ("changed", trimmed), ("verified", truth)):
                v = (
                    np.stack([x.sum(0) for x in hidden(ims, z, s, model, regions=regs)])
                    @ w[s]
                )
                hit = [
                    len(q) == len(t) and matched(q, t).all()
                    for q, t in zip(regs, truth, strict=True)
                ]
                data.setdefault(f"{s}_{tag}_direct", []).append(v)
                data.setdefault(f"{s}_{tag}_complete", []).append(hit)
                metrics = []
                for counts, sites, total, assignment in seq:
                    idx = [2 * j + n - 1 for j, n in zip(sites, counts, strict=True)]
                    site = sum(v[2 * j + n - 1] for j, n in enumerate(assignment))
                    estimated, route = remember(v[idx], np.asarray(centers)[idx])
                    metrics.append(
                        [
                            abs(site - total) < 0.5,
                            abs(estimated - total) < 0.5,
                            abs(v[idx].max() - total) < 0.5,
                            abs(v[idx].sum() - total) < 0.5,
                            len(route) == len(sites)
                            and np.array_equal(
                                np.equal.outer(route, route),
                                np.equal.outer(sites, sites),
                            ),
                            abs(future[ASSIGN.index(assignment)] - total) < 0.5,
                        ]
                    )
                data.setdefault(f"{s}_{tag}", []).append(metrics)
    (dest / "manifest.json").write_text(
        json.dumps(dict(ids=ids, rejected=dict(reject))) + "\n"
    )
    np.savez_compressed(root / f"out-{c}.npz", **data)


def summary(root):
    rd = draws(4, 16, 385119)
    out = {}
    gates = {}
    for s in (0, 1):
        for tag in ("whole", "changed", "verified"):
            key = f"{s}_{tag}"
            m = np.concatenate([np.load(root / f"out-{c}.npz")[key] for c in range(4)])
            cell = out[key] = {
                k: describe(m[:, :, i].mean(1), rd)
                for i, k in enumerate(
                    (
                        "site_supplied",
                        "site_from_rgb",
                        "max",
                        "sum",
                        "association_equal",
                        "future",
                    )
                )
            }
            for name in ("direct", "complete"):
                a = np.concatenate(
                    [np.load(root / f"out-{c}.npz")[key + "_" + name] for c in range(4)]
                )
                if name == "direct":
                    a = abs(a - np.tile([1, 2], 3)) < 0.5
                cell[name] = describe(a.mean(1), rd)
        gates[s] = (
            out[f"{s}_changed"]["site_from_rgb"][0] >= 0.90
            and out[f"{s}_verified"]["site_supplied"][0] > 0.95
        )
    (root / "summary.json").write_text(
        json.dumps(
            dict(systems=out, gates=gates, qualify=all(gates.values())), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        summary(a.root)
    else:
        cache(a.root, a.cell)
