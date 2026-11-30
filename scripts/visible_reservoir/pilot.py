"""Pilot kinematic round trips between a visible side tray and a rearranging main tray."""

import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import label
from inventory_static.render import (
    Reject,
    RustBackend,
    box_tokens,
    downsample,
    episode,
    hopper_px,
    jepamath_engine,
    scene,
)
from resize_lesson.render import sizes


def camera_frames(base, poses, *, box_aspects=None):
    sims = []
    for xy, z, radii in poses:
        ep = episode(
            base,
            "visible reservoir",
            [(p, s, "box") for p, s in zip(xy, radii, strict=True)],
        )
        objects = [
            o.model_copy(update=dict(start_pos=(*pos, float(h))))
            for o, pos, h in zip(ep.objects, xy, z, strict=True)
        ]
        if box_aspects is not None:
            rects = []
            for obj, radius, aspect in zip(
                objects, radii, box_aspects[: len(objects)], strict=True
            ):
                half_width = np.sqrt(np.pi * aspect) * radius / 2
                half_depth = np.sqrt(np.pi / aspect) * radius / 2
                rects.append(
                    obj.model_copy(
                        update=dict(
                            shape="box", size=(half_width, half_depth, obj.size[1])
                        )
                    )
                )
                assert np.isclose(4 * half_width * half_depth, np.pi * radius**2)
            objects = rects
        sims.append(RustBackend(ep.model_copy(update=dict(objects=objects)), None))
    chunks = []
    ids = []
    for i in range(0, len(sims), 12):
        rgb, seg = jepamath_engine.render_batch([s.eng for s in sims[i : i + 12]])
        chunks.extend(downsample(rgb, 128))
        ids.extend(seg[:, :: seg.shape[1] // 128, :: seg.shape[2] // 128])
    return np.stack(chunks), np.stack(ids)


def build(seed, cell, total, first_occupied, reverse_final, *, endpoint_scene=None):
    base = scene(seed, cell)
    bx = np.array(base.scene.box.center)
    hp = np.array(base.scene.hopper.center)
    mid = (bx + hp) / 2
    cam = base.scene.camera.model_copy(
        update=dict(
            pos=(mid[0] + 0.015, mid[1] - 0.12, 0.83), lookat=(*mid, 0.03), fovy=48.0
        )
    )
    base = base.model_copy(
        update=dict(scene=base.scene.model_copy(update=dict(camera=cam)))
    )
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper
    empty = camera_frames(base, [(np.empty((0, 2)), [], [])])[0][0]
    zbox = base.scene.box.wall_thickness + 0.022
    zside = base.scene.hopper.wall_thickness + 0.022
    rng = np.random.default_rng([seed, 258471])
    order = np.array([first_occupied, 1 - first_occupied] * 2)
    if reverse_final:
        order[2:] = order[2:][::-1]
    anchors = []
    angles = []
    target_r = []
    centers = []
    # Independent endpoint phases avoid making consecutive views preferred matches.
    for occ in order:
        phase = rng.uniform(-np.pi, np.pi)
        n = total - int(occ)
        gaps = rng.uniform(0.65, 1.45, total)
        angle = phase + 2 * np.pi * np.r_[0, np.cumsum(gaps[:-1])] / gaps.sum()
        radius = rng.uniform(0.060, 0.095, total)
        center = bx + rng.uniform(-0.025, 0.025, 2)
        pos = center + np.stack([np.cos(angle), np.sin(angle)], 1) * radius[:, None]
        dims = 0.78 * sizes(rng, n)
        if occ:
            dims = np.append(dims, rng.uniform(0.014, 0.021))
        side = hp + rng.uniform(-0.012, 0.012, 2)
        anchors.append((pos, side, dims))
        angles.append(angle)
        target_r.append(radius)
        centers.append(center)

    def state(pos, side, dims, occ):
        xy = pos.copy()
        z = np.full(total, zbox)
        n = total - int(occ)
        if (
            np.abs(pos[:n] - bx) + dims[:n, None] + 0.002
            >= np.array(base.scene.box.inner_size) / 2
        ).any():
            raise Reject("tray clearance")
        a, b = np.triu_indices(n, 1)
        if (np.linalg.norm(pos[a] - pos[b], axis=1) <= dims[a] + dims[b] + 0.002).any():
            raise Reject("piece clearance")
        if occ:
            xy[-1] = side
            z[-1] = zside
        return xy, z, dims.copy()

    poses = [state(*anchors[0], order[0])]
    anchor_ix = [0]
    carry = []
    checkpoints = []
    for j in range(3):
        p, side, dims = anchors[j]
        occ = order[j]
        nxt = order[j + 1]
        start = state(p, side, dims, occ)
        land = state(p, side, dims, nxt)
        lifted = max(base.scene.box.wall_height, base.scene.hopper.wall_height) + 0.10
        for t in np.linspace(0, 1, 13)[1:]:
            u = np.clip((t - 0.22) / 0.56, 0, 1)
            xy = (1 - u) * start[0] + u * land[0]
            h = start[1].copy()
            if occ != nxt:
                h[-1] = np.interp(
                    t, [0, 0.22, 0.78, 1], [start[1][-1], lifted, lifted, land[1][-1]]
                )
            poses.append((xy, h, dims.copy()))
            if occ != nxt and 0.36 <= t <= 0.67:
                carry.append(len(poses) - 1)
        checkpoints.append(len(poses) - 1)
        newpos, newside, newdim = anchors[j + 1]
        # Match circular phases using one common wrap, so neighbors retain angular order.
        delta = angles[j + 1] - angles[j]
        delta -= 2 * np.pi * np.round(delta[0] / (2 * np.pi))
        for t in np.linspace(0, 1, 13)[1:]:
            angle = angles[j] + t * delta
            rad = (1 - t) * target_r[j] + t * target_r[j + 1]
            center = (1 - t) * centers[j] + t * centers[j + 1]
            pos = center + np.stack([np.cos(angle), np.sin(angle)], 1) * rad[:, None]
            poses.append(
                state(
                    pos, (1 - t) * side + t * newside, (1 - t) * dims + t * newdim, nxt
                )
            )
        anchor_ix.append(len(poses) - 1)
    rgb, ids = camera_frames(base, poses)
    imgs = rgb[anchor_ix]
    delta = abs(imgs.astype(np.int16) - empty).max(-1) > 10
    visible = delta[:, hopper].sum(-1)
    inferred = visible >= 8
    if not np.array_equal(inferred, order):
        raise Reject("side cue")
    # Counterfactual removal verifies that no side pixels leak into the main input.
    without = [
        (poses[i][0][:-1], poses[i][1][:-1], poses[i][2][:-1]) for i in anchor_ix
    ]
    removed = camera_frames(base, without)[0]
    mobile_change = (imgs != removed).any(-1)
    if (
        mobile_change[order.astype(bool)][:, ~hopper].any()
        or mobile_change[~order.astype(bool)][:, hopper].any()
    ):
        raise Reject("crop leakage")
    if (removed != empty)[:, hopper].any():
        raise Reject("resident affects side cue")
    min_main = 100000
    for k, i in enumerate(anchor_ix):
        cc, _ = label(delta[k] & keep, np.ones((3, 3)))
        n = total - order[k]
        if (np.bincount(cc.ravel())[1:] >= 3).sum() != n:
            raise Reject("anchor separation")
        min_main = min(
            min_main, *[int(((ids[i] == oid + 1) & keep).sum()) for oid in range(n)]
        )
    min_carry = int(min((ids[i] == total).sum() for i in carry))
    min_path = int(min((ids == oid + 1).sum((1, 2)).min() for oid in range(total)))
    if min_main < 8 or min_carry < 8 or min_path < 8:
        raise Reject("visibility")
    for j, start in enumerate(checkpoints):
        nmain = total - order[j + 1]
        for im in rgb[start : anchor_ix[j + 1] + 1]:
            moving = (abs(im.astype(np.int16) - empty).max(-1) > 10) & keep
            cc, _ = label(moving, np.ones((3, 3)))
            if (np.bincount(cc.ravel())[1:] >= 3).sum() != nmain:
                raise Reject("rearrangement separation")
    occupied_images = imgs[order.astype(bool)]
    if (
        abs(occupied_images[0].astype(np.int16) - occupied_images[1]).max(-1)[hopper]
        > 10
    ).sum() < 8:
        raise Reject("identical occupied side appearance")
    # Apply the same displacement requirement to positive and negative candidate pairs.
    targets = [
        2 + np.flatnonzero(inferred[2:] == state).item() for state in inferred[:2]
    ]
    distance = min(
        np.linalg.norm(
            poses[anchor_ix[k]][0][: total - 1]
            - poses[anchor_ix[other]][0][: total - 1],
            axis=1,
        ).min()
        for k in range(2)
        for other in (2, 3)
    )
    if distance < 0.013:
        raise Reject("repeated layout")
    masks = delta & keep
    area = masks.sum((1, 2))
    center = np.array([np.array(np.where(mask)).mean(axis=1) for mask in masks])

    def branch_score(values):
        dist = abs(values[:2, None] - values[targets][None]).sum(-1)
        margin = np.r_[
            dist[0, 1] - dist[0, 0],
            dist[1, 0] - dist[1, 1],
            dist[1, 0] - dist[0, 0],
            dist[0, 1] - dist[1, 1],
        ]
        return float(((margin > 0) + 0.5 * (margin == 0)).mean())

    summary = dict(
        seed=seed,
        total=total,
        first_occupied=first_occupied,
        side_order=order.tolist(),
        side_pixels=visible.tolist(),
        main_pixels=area.tolist(),
        min_core=min_main,
        min_carry=min_carry,
        min_path=min_path,
        min_resident_move_m=float(distance),
        area_score=branch_score(area[:, None]),
        center_score=branch_score(center),
        pixel_score=branch_score(imgs[:, keep].astype(np.int32).reshape(4, -1)),
    )
    if endpoint_scene is not None:
        endpoint_scene.update(base=base, poses=[poses[i] for i in anchor_ix])
    return (
        dict(
            frames=imgs,
            movie=rgb,
            anchor_ix=anchor_ix,
            empty=empty,
            hopper=hopper,
            ring=ring,
            box=box,
        ),
        summary,
    )


def run(root, cell, count, base):
    d = root / f"cell-{cell}"
    d.mkdir(exist_ok=True, parents=True)
    rows = []
    miss = Counter()
    for a in range(min(10000, 20 * count)):
        sid = base + cell * 10000 + a
        i = len(rows)
        try:
            frames, row = build(
                sid, cell, 3 + (i + cell) % 3, (i + cell) % 2, (i // 2 + cell) % 2
            )
        except Reject as e:
            miss[str(e)] += 1
            continue
        if i:
            frames.pop("movie")
        np.savez_compressed(d / f"{sid}.npz", **frames)
        rows.append(row)
        if len(rows) == count:
            break
    (d / "manifest.json").write_text(json.dumps(dict(rows=rows, rejected=miss)))
    print(cell, len(rows), miss, flush=True)
    assert len(rows) == count


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int)
    p.add_argument("count", type=int)
    p.add_argument("--base", type=int, required=True)
    run(**vars(p.parse_args()))
