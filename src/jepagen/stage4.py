"""Stage 4 dataset and evaluation suite generator (Grounded Symbolic Arithmetic).

Pure-CPU MuJoCo rendering via symworld.enable_cpu_egl() (0% GPU usage).
Disjoint seed ranges:
  - stage4_grounded_ordered_128 : seeds [500_000, 512_000) -> 12,000 clips (Font A, ordered)
  - stage4_homesign_128         : seeds [520_000, 532_000) -> 12,000 clips (Font A, scrambled control)
  - stage4_direct_eq_128        : seeds [540_000, 552_000) -> 12,000 clips (Font A, pure sym eq, S_0 always)
  - stage4_eval_128             : seeds [560_000, ...)       -> stage4_eval_128.tar + manifest + preview PNG
"""

from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import os
import shutil
import tarfile
import time
from typing import Literal

from .symworld import (  # sets CPU Mesa EGL env vars before MuJoCo
    GLYPH_EQ, GLYPH_MINUS, GLYPH_PLUS, SEG_GLYPH, SymSceneConfig, SymWorldRenderer,
    _small_hopper_grid, enable_cpu_egl, glyph_token_mask, make_glyph_textures,
    measure_glyph_ink_and_l2, render_box_candidates, render_glyph_candidates,
    render_sign_candidates, sample_glyph_style, sample_sym_scene, sample_tray_objects,
    sign_token_mask, tray_token_mask,
)
from .sampler import _z_extent  # noqa: E402
from .shards import check_disk  # noqa: E402
from .spec import ObjectSpec, Transfer  # noqa: E402
from .stage2 import (  # noqa: E402
    _area_matched_recipe, _build_area_matched_hopper, _build_mixed_hopper,
    _cell_xy_grid, _mixed_hopper_positions, _pack_frames, render_list_episode,
)
from .stage3 import _plaque_pixel_mask, render_glyph_pair_episode  # noqa: E402

import numpy as np  # noqa: E402
import mujoco  # noqa: E402
from PIL import Image  # noqa: E402
import webdataset as wds  # noqa: E402

CFG = SymSceneConfig()

# Strictly disjoint arithmetic pairs; ZERO 7 or 8 appears anywhere in TRAIN_ADD or TRAIN_SUB.
TRAIN_ADD: tuple[tuple[int, int], ...] = (
    (1, 1), (1, 2), (2, 1), (1, 3), (2, 2), (3, 1),
    (1, 4), (4, 1), (1, 5), (4, 2), (5, 1),
)  # 11 pairs, sums in 2..6
HELD_ADD: tuple[tuple[int, int], ...] = ((2, 3), (3, 2), (2, 4), (3, 3))  # 4 pairs, sums in 5..6
UNSEEN_ADD_78_CORE: tuple[tuple[int, int], ...] = (
    (2, 5), (3, 4), (4, 3), (5, 2), (3, 5), (4, 4), (5, 3),
)  # 7 pairs, a,b in 1..5, sums in 7..8
UNSEEN_ADD_78: tuple[tuple[int, int], ...] = UNSEEN_ADD_78_CORE + ((1, 6), (6, 1), (2, 6), (6, 2))  # 11 pairs

TRAIN_SUB: tuple[tuple[int, int], ...] = (
    (2, 1), (3, 1), (3, 2), (4, 1), (4, 2), (4, 3),
    (5, 1), (5, 4), (6, 1), (6, 3), (6, 5),
)  # 11 pairs, a in 2..6, diffs in 1..5
HELD_SUB: tuple[tuple[int, int], ...] = ((5, 2), (5, 3), (6, 2), (6, 4))  # 4 pairs, diffs in 2..4
UNSEEN_SUB_78: tuple[tuple[int, int], ...] = (
    (7, 1), (7, 2), (7, 3), (7, 4), (7, 5),
    (8, 1), (8, 2), (8, 3), (8, 4), (8, 5),
)  # 10 pairs, a in 7..8, diffs in 2..7


def _arith_result(op: Literal["+", "-"], a: int, b: int) -> int:
    c = (a + b) if op == "+" else (a - b)
    if not 1 <= c <= 8:
        raise ValueError(f"invalid arithmetic result {a}{op}{b}={c} (must be in 1..8)")
    return c


def _arith_sign_schedule(
    rng: np.random.Generator,
    op: Literal["+", "-"],
    a: int,
    b: int,
    ordered: bool,
    nohint: bool = False,
) -> list[tuple[float, float, int]]:
    """Return non-leaking slots 1..5 counting-on/down trace + target S_c in slots 6..7."""
    c = _arith_result(op, a, b)
    if nohint:
        return [(6.0, 8.0, c)]
    k_vis = min(5, b)
    if ordered:
        tail = [c - k_vis + i for i in range(k_vis)] if op == "+" else [c + k_vis - i for i in range(k_vis)]
    else:
        pool = [s for s in range(1, 9) if s != c]
        tail = [int(x) for x in rng.choice(pool, size=k_vis, replace=False)]
    slot_signs = [tail[0]] * (5 - k_vis) + tail
    sched = [(float(1 + i), float(2 + i), sv) for i, sv in enumerate(slot_signs)] + [(6.0, 8.0, c)]
    assert all(s != c for _, te, s in sched if te <= 6.0 + 1e-9), "result sign leaked before slot 6"
    return sched


def _list_sequence_bwd(
    rng: np.random.Generator,
    seed: int,
    ordered: bool,
    target_end: int | None = None,
    force_tail_slots67: bool = False,
) -> tuple[list[tuple[float, float, int]], dict]:
    """Generate a descending List Recitation sign_schedule (8->1) and metadata."""
    if target_end is not None:
        if not 1 <= target_end <= 7:
            raise ValueError(f"backward list target_end must be in 1..7, got {target_end}")
        L = min(5, 8 - target_end)
        seq = [target_end + L - i for i in range(L + 1)]
        start_slot = 6 - L
        sched = [(float(start_slot + i), float(start_slot + i + 1), seq[i]) for i in range(L)]
        sched.append((6.0, 8.0 if force_tail_slots67 else 7.0, seq[-1]))
        return sched, {"seq": seq, "start_slot": start_slot, "target_end": target_end}

    # Training mode: uniform coverage of transitions S_k -> S_{k-1}; 15% reinforce ordered 8 -> 7 boundary
    if ordered and rng.random() < 0.15:
        seq = [8, 7]
        sched = [(5.0, 6.0, 8), (6.0, 8.0, 7)]
        return sched, {"seq": seq, "start_slot": 5, "length": 2, "boundary_87": True}
    L = int(rng.integers(2, 9))
    start_val = ((seed + int(rng.integers(0, 8))) % (9 - L)) + L
    if ordered:
        seq = [start_val - i for i in range(L)]
    else:
        seq = [int(x) for x in rng.permutation(np.arange(1, 9))[:L]]
    if L <= 7 and rng.random() < 0.5:
        s0 = 7 - L
        sched = [(float(s0 + i), float(s0 + i + 1), seq[i]) for i in range(L - 1)]
        sched.append((6.0, 8.0, seq[-1]))
    else:
        max_start_slot = 8 - L
        s0 = int(rng.integers(0, max_start_slot + 1)) if max_start_slot > 0 else 0
        sched = [(float(s0 + i), float(s0 + i + 1), seq[i]) for i in range(L)]
    return sched, {"seq": seq, "start_slot": s0, "length": L}


def render_list_bwd_episode(
    seed: int,
    ordered: bool,
    target_end: int | None = None,
    force_tail_slots67: bool = False,
    with_candidates: bool = False,
    allow_bg_objects: bool = True,
) -> tuple[np.ndarray, dict]:
    """Render backward counting recitation (8 -> 1) with optional N-independent static bg objects."""
    rng = np.random.default_rng(seed * 1009 + (113 if ordered else 127))
    scene, phys = sample_sym_scene(rng, CFG)
    sched, info = _list_sequence_bwd(rng, seed, ordered, target_end=target_end, force_tail_slots67=force_tail_slots67)

    use_bg = (target_end is None) and allow_bg_objects and (not info.get("boundary_87")) and (rng.random() < 0.5)
    if use_bg and sched and sched[0][0] > 0.0:
        sched = [(0.0, sched[0][1], sched[0][2]), *sched[1:]]
        info = {**info, "start_slot": 0}
    frames = None
    sm = bm = None
    n_box = n_hop = 0
    if use_bg:
        for attempt in range(4):
            rng_bg = np.random.default_rng(seed * 1009 + (113 if ordered else 127) + 50000 + attempt * 9973)
            n_box = int(rng_bg.integers(1, 9))
            n_hop = int(rng_bg.integers(0, 9))
            smode: Literal["size_matched", "area_matched"] = "size_matched" if rng_bg.random() < 0.5 else "area_matched"
            hmode: Literal["size_matched", "area_matched"] = "area_matched" if n_hop >= 5 else "size_matched"
            objs, _ = sample_tray_objects(rng_bg, scene, n_box, n_hop, smode, hopper_size_mode=hmode)
            r = SymWorldRenderer(scene, objs, phys, cfg=CFG, sign_schedule=sched)
            try:
                frames_cand, _, nfin = r.render_clip()
                sm = sign_token_mask(scene.camera)
                bm = tray_token_mask(scene.camera, scene.box)
            finally:
                r.close()
            if nfin == n_box:
                frames = frames_cand
                break
        if frames is None:
            raise RuntimeError(f"Backward list bg-object physics failed (seed={seed})")
    else:
        r = SymWorldRenderer(scene, [], phys, cfg=CFG, sign_schedule=sched)
        try:
            frames, _, nfin = r.render_clip()
            sm = sign_token_mask(scene.camera)
            bm = tray_token_mask(scene.camera, scene.box)
        finally:
            r.close()
        assert nfin == 0

    meta: dict = {
        "task": "list_bwd", "mode": "ordered" if ordered else "scrambled", "seed": seed, **info,
        "bg_box_n": n_box, "bg_hop_n": n_hop, "sign_tokens": sm, "box_tokens": bm,
    }
    if with_candidates:
        meta["sign_candidates"] = render_sign_candidates(scene, [], phys, cfg=CFG)[:, 0]
    return frames, meta


def _place_obj(o: ObjectSpec, region: Literal["box", "hopper"], xy: tuple[float, float], scene) -> ObjectSpec:
    wall_t = scene.box.wall_thickness if region == "box" else scene.hopper.wall_thickness
    z = wall_t + _z_extent(o.shape, o.size) + 0.002
    return o.model_copy(update={"start_region": region, "start_pos": (xy[0], xy[1], z)})


def _setup_phys_arith(
    rng: np.random.Generator,
    scene,
    op: Literal["+", "-"],
    a: int,
    b: int,
    size_mode: Literal["size_matched", "area_matched", "size_opposed"],
    seed: int = 0,
) -> tuple[list[ObjectSpec], list[Transfer], list[int], float]:
    """Configure anti-shortcut initial box/hopper objects & c-independent transfer schedule."""
    c = _arith_result(op, a, b)
    box_slots = _cell_xy_grid(scene.box, rng, 9)

    if size_mode == "area_matched":
        pool, by_tier = _build_area_matched_hopper(rng, scene)
        final_ids = _area_matched_recipe(by_tier, c)
        big_set: set[int] = set()
        hop_slots = _small_hopper_grid(scene.hopper, rng, 16)
        big_slots: list[tuple[float, float]] = []
    elif size_mode == "size_opposed":
        pool, big_ids, small_ids = _build_mixed_hopper(rng, scene)
        rng.shuffle(big_ids)
        rng.shuffle(small_ids)
        big_set = set(big_ids)
        final_ids = big_ids[:c] if c <= 4 else small_ids[:c]
        big_slots, hop_slots = _mixed_hopper_positions(scene.hopper, rng)
    elif size_mode == "size_matched":
        n_pool = max(c, a) + int(rng.integers(1, 4))
        pool, _ = sample_tray_objects(rng, scene, 0, n_pool, "size_matched", hopper_size_mode="size_matched")
        final_ids = [o.id for o in pool[:c]]
        big_set = set()
        hop_slots = _small_hopper_grid(scene.hopper, rng, 16)
        big_slots = []
    else:
        raise ValueError(f"unknown size_mode {size_mode!r}")

    final_set = set(final_ids)
    rest_ids = [o.id for o in pool if o.id not in final_set]
    rng.shuffle(rest_ids)
    obj_by_id = {o.id: o for o in pool}

    if op == "+":
        box_start_ids = final_ids[:a]
        transfer_oids = final_ids[a:]
        hop_stay_ids = rest_ids
        drop_targets: list[tuple[str, str, tuple[float, float]]] = [
            ("hopper", "box", box_slots[a + i]) for i in range(b)
        ]
    else:
        transfer_oids = rest_ids[:b]
        box_start_ids = final_ids + transfer_oids
        hop_stay_ids = rest_ids[b:]
        drop_targets = []

    objs: list[ObjectSpec] = [
        _place_obj(obj_by_id[oid], "box", box_slots[i], scene) for i, oid in enumerate(box_start_ids)
    ]

    if size_mode == "size_opposed":
        # Separate big corner slots from small inner slots so subtraction transfers never collide
        b_idx = s_idx = 0
        for oid in hop_stay_ids:
            if oid in big_set:
                objs.append(_place_obj(obj_by_id[oid], "hopper", big_slots[b_idx], scene))
                b_idx += 1
            else:
                objs.append(_place_obj(obj_by_id[oid], "hopper", hop_slots[s_idx], scene))
                s_idx += 1
        if op == "-":
            for oid in transfer_oids:
                if oid in big_set:
                    xy = big_slots[b_idx]; b_idx += 1
                else:
                    xy = hop_slots[s_idx]; s_idx += 1
                drop_targets.append(("box", "hopper", xy))
    else:
        for i, oid in enumerate(hop_stay_ids):
            objs.append(_place_obj(obj_by_id[oid], "hopper", hop_slots[i], scene))
        if op == "-":
            off = len(hop_stay_ids)
            for i in range(b):
                drop_targets.append(("box", "hopper", hop_slots[off + i]))
        else:
            # Place transfer_oids in remaining free hopper slots if needed (for non-size_opposed)
            off = len(hop_stay_ids)
            for i, oid in enumerate(transfer_oids):
                objs.append(_place_obj(obj_by_id[oid], "hopper", hop_slots[off + i], scene))

    if size_mode == "size_opposed" and op == "+":
        # Transferring objects begin in hopper; assign them unused big/small hopper coordinates
        b_used = sum(1 for oid in hop_stay_ids if oid in big_set)
        s_used = sum(1 for oid in hop_stay_ids if oid not in big_set)
        for oid in transfer_oids:
            if oid in big_set:
                objs.append(_place_obj(obj_by_id[oid], "hopper", big_slots[b_used], scene))
                b_used += 1
            else:
                objs.append(_place_obj(obj_by_id[oid], "hopper", hop_slots[s_used], scene))
                s_used += 1

    rng_t = np.random.default_rng(seed * 7919 + 42)
    t0 = float(rng_t.uniform(1.00, 1.30))
    t1 = float(rng_t.uniform(4.80, 5.60))
    dt_slot = (t1 - t0) / b
    dur = min(0.85, max(0.57, dt_slot - 0.015))
    trs = [
        Transfer(src=src, dst=dst, t_start=t0 + i * dt_slot, t_end=t0 + i * dt_slot + dur, drop_xy=dxy)
        for i, (src, dst, dxy) in enumerate(drop_targets)
    ]
    return objs, trs, transfer_oids, round(t1 - t0, 4)


def render_phys_arith_episode(
    seed: int,
    op: Literal["+", "-"],
    a: int,
    b: int,
    ordered: bool,
    size_mode: Literal["size_matched", "area_matched", "size_opposed"],
    with_glyph: bool = False,
    nohint: bool = False,
    font_split: Literal["A", "B"] = "A",
    with_candidates: bool = False,
) -> tuple[np.ndarray, dict]:
    """Render physical a+b / a-b transfer episode from a initial box items to c final items."""
    c = _arith_result(op, a, b)
    op_gid = GLYPH_PLUS if op == "+" else GLYPH_MINUS
    salt = (211 if op == "+" else 223) + (0 if ordered else 7)
    for attempt in range(10):
        rng = np.random.default_rng(seed * 1009 + salt + attempt * 9973)
        scene, phys = sample_sym_scene(rng, CFG, include_glyph=bool(with_glyph or with_candidates))
        style = sample_glyph_style(rng, font_split=font_split, jitter=True)
        tex = make_glyph_textures(style, include_ops=True)
        objs, trs, transfer_oids, dur_s = _setup_phys_arith(rng, scene, op, a, b, size_mode, seed=seed)

        sign_sched = _arith_sign_schedule(rng, op, a, b, ordered=ordered, nohint=nohint)
        glyph_sched = (
            [(0.0, 1.0, a), (1.0, 2.0, op_gid), (2.0, 3.0, b), (3.0, 6.0, GLYPH_EQ), (6.0, 8.0, c)]
            if with_glyph else []
        )
        r = SymWorldRenderer(
            scene, objs, phys, cfg=CFG, transfers=trs, sign_schedule=sign_sched, transfer_oids=transfer_oids,
            show_glyph_plaque=with_glyph, glyph_schedule=glyph_sched, glyph_textures=tex if with_glyph else None,
        )
        try:
            frames, seg, nfin = r.render_clip()
            final_ids = r.box_object_ids()
        finally:
            r.close()
        if nfin != c:
            continue

        area_px = int(np.isin(seg[-1], [oid + 1 for oid in final_ids]).sum())
        sm = sign_token_mask(scene.camera)
        gm = glyph_token_mask(scene.camera)
        bm = tray_token_mask(scene.camera, scene.box)
        meta: dict = {
            "task": "phys_arith", "op": op, "a": a, "b": b, "c": c,
            "mode": "ordered" if ordered else "scrambled", "size_mode": size_mode,
            "with_glyph": with_glyph, "nohint": nohint,
            "font_split": font_split, "font_file": style["font_file"],
            "box_obj_area_px": area_px, "transfer_duration_s": dur_s,
            "sign_tokens": sm, "glyph_tokens": gm, "box_tokens": bm,
        }
        if with_candidates:
            r_nh = SymWorldRenderer(
                scene, objs, phys, cfg=CFG, transfers=trs,
                sign_schedule=[(6.0, 8.0, c)], transfer_oids=transfer_oids,
            )
            try:
                fr_nh, _, nfin_nh = r_nh.render_clip()
            finally:
                r_nh.close()
            if nfin_nh != c:
                continue
            meta["frames_nohint"] = fr_nh
            meta["sign_candidates"] = render_sign_candidates(scene, objs, phys, cfg=CFG)[:, 0]
            meta["glyph_ctx"] = render_glyph_candidates(scene, [], phys, tex, cfg=CFG)[:, 0]
        return frames, meta
    raise RuntimeError(f"Physical arithmetic failed physics (seed={seed}, {a}{op}{b})")


def render_sym_arith_episode(
    seed: int,
    op: Literal["+", "-"],
    a: int,
    b: int,
    ordered: bool,
    font_split: Literal["A", "B"] = "A",
    mode: Literal["pure", "counton"] = "pure",
    direct_no_sign: bool = False,
    with_candidates: bool = False,
    with_op_audit: bool = False,
) -> tuple[np.ndarray, dict]:
    """Render an object-free symbolic equation episode `a op b = c` on GlyphCard."""
    c = _arith_result(op, a, b)
    op_gid = GLYPH_PLUS if op == "+" else GLYPH_MINUS
    salt = (251 if op == "+" else 263) + (0 if ordered else 7)
    rng = np.random.default_rng(seed * 1009 + salt)
    scene, phys = sample_sym_scene(rng, CFG, include_glyph=True)
    style = sample_glyph_style(rng, font_split=font_split, jitter=True)
    tex = make_glyph_textures(style, include_ops=True)
    glyph_sched = [(0.0, 1.0, a), (1.0, 2.0, op_gid), (2.0, 3.0, b), (3.0, 6.0, GLYPH_EQ), (6.0, 8.0, c)]

    if direct_no_sign:
        sign_sched: list[tuple[float, float, int]] = []
    elif mode == "pure":
        sign_sched = [(6.0, 8.0, c)]
    else:
        sign_sched = _arith_sign_schedule(rng, op, a, b, ordered=ordered, nohint=False)

    r = SymWorldRenderer(
        scene, [], phys, cfg=CFG, sign_schedule=sign_sched,
        show_glyph_plaque=True, glyph_schedule=glyph_sched, glyph_textures=tex,
    )
    try:
        frames, _, nfin = r.render_clip()
    finally:
        r.close()
    assert nfin == 0

    sm = sign_token_mask(scene.camera)
    gm = glyph_token_mask(scene.camera)
    meta: dict = {
        "task": "sym_arith", "op": op, "a": a, "b": b, "c": c,
        "mode": mode, "ordered": ordered, "direct_no_sign": direct_no_sign,
        "n_objects": 0, "font_split": font_split, "font_file": style["font_file"],
        "sign_tokens": sm, "glyph_tokens": gm,
    }
    if with_candidates:
        # Render both pure (S_0 in 0..5) and trace versions plus operator probe & neutral s0_frame
        r_p = SymWorldRenderer(
            scene, [], phys, cfg=CFG, sign_schedule=[(6.0, 8.0, c)],
            show_glyph_plaque=True, glyph_schedule=glyph_sched, glyph_textures=tex,
        )
        tr_sched = _arith_sign_schedule(np.random.default_rng(seed * 313 + 7), op, a, b, ordered=ordered, nohint=False)
        r_t = SymWorldRenderer(
            scene, [], phys, cfg=CFG, sign_schedule=tr_sched,
            show_glyph_plaque=True, glyph_schedule=glyph_sched, glyph_textures=tex,
        )
        op_probe_sched = [(0.0, 1.0, 2), (1.0, 2.0, op_gid), (2.0, 3.0, 1), (3.0, 6.0, GLYPH_EQ)]
        r_op = SymWorldRenderer(
            scene, [], phys, cfg=CFG, sign_schedule=[],
            show_glyph_plaque=True, glyph_schedule=op_probe_sched, glyph_textures=tex,
        )
        try:
            fr_pure, _, _ = r_p.render_clip()
            fr_trace, _, _ = r_t.render_clip()
            fr_op, _, _ = r_op.render_clip()
        finally:
            r_p.close(); r_t.close(); r_op.close()

        meta["frames_pure"] = fr_pure
        meta["frames_trace"] = fr_trace
        meta["op_probe_frames"] = fr_op[:24]
        meta["s0_frame"] = render_glyph_candidates(scene, [], phys, tex, cfg=CFG, glyph_ids=(0,))[0, 0]
        meta["glyph_candidates"] = render_glyph_candidates(scene, [], phys, tex, cfg=CFG)[:, 0]
        meta["sign_candidates"] = render_sign_candidates(scene, [], phys, cfg=CFG)[:, 0]
        if with_op_audit:
            px_mask = np.kron(gm, np.ones((CFG.patch, CFG.patch), dtype=bool))
            plq_mask = _plaque_pixel_mask(scene, phys, gm)
            cands_0_11 = render_glyph_candidates(
                scene, [], phys, tex, cfg=CFG, glyph_ids=tuple(range(12)),
            )[:, 0]
            inks, l2_tok, l2_plq = measure_glyph_ink_and_l2(cands_0_11, plq_mask, px_mask)
            meta["glyph_ink_fracs"] = inks
            meta["min_l2_tok"] = l2_tok
            meta["min_l2_plq"] = l2_plq
            meta["audit_glyphs_0_11"] = cands_0_11
    return frames, meta


def _render_eq_ctx_slots(scene, phys, tex: dict[int, np.ndarray],
                         oct_eqs: list[tuple[Literal["+", "-"], int, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Render compact [8, 4, H, W, 3] slot frames (a, op, b, =) plus neutral/1/2 frames for 8 equations."""
    r = SymWorldRenderer(scene, [], phys, cfg=CFG, show_glyph_plaque=True, glyph_textures=tex)
    try:
        r.set_sign(0)
        r.d.mocap_pos[r.claw_mocap] = phys.claw_home
        # Pre-render G_0/1/2 plus every glyph used by oct_eqs (1..11) on this empty scene once
        glyph_imgs: dict[int, np.ndarray] = {}
        needed = [0, 1, 2]
        for op_i, a_i, b_i in oct_eqs:
            op_gid = GLYPH_PLUS if op_i == "+" else GLYPH_MINUS
            needed.extend((a_i, op_gid, b_i, GLYPH_EQ))
        for gid in needed:
            if gid not in glyph_imgs:
                r.set_glyph(gid)
                mujoco.mj_forward(r.m, r.d)
                rgb, _ = r.render_frame()
                glyph_imgs[gid] = rgb
        out = []
        for op_i, a_i, b_i in oct_eqs:
            op_gid = GLYPH_PLUS if op_i == "+" else GLYPH_MINUS
            out.append(np.stack([glyph_imgs[a_i], glyph_imgs[op_gid], glyph_imgs[b_i], glyph_imgs[GLYPH_EQ]], axis=0))
        return np.stack(out), glyph_imgs[0], glyph_imgs[1], glyph_imgs[2]
    finally:
        r.close()


EQ_OCTUPLE_BASE: tuple[tuple[Literal["+", "-"], int, int], ...] = (
    ("-", 5, 4), ("-", 5, 3), ("-", 6, 3), ("-", 6, 2),
    ("+", 2, 3), ("+", 3, 3), ("+", 3, 4), ("+", 4, 4),
)

# Operator-balanced octuple for Program v3: '-' at {1, 4, 6, 7} (mean=4.5), '+' at {2, 3, 5, 8} (mean=4.5).
# Exact 0.000 Spearman correlation between operator polarity and target cardinality.
EQ_OCTUPLE_V3: tuple[tuple[Literal["+", "-"], int, int], ...] = (
    ("-", 5, 4), ("+", 1, 1), ("+", 1, 2), ("-", 6, 2),
    ("+", 2, 3), ("-", 7, 1), ("-", 8, 1), ("+", 4, 4),
)


def render_sym2phys_eval(
    seed: int,
    op: Literal["+", "-"],
    a: int,
    b: int,
    size_mode: Literal["area_matched", "size_opposed"],
    font_split: Literal["A", "B"] = "B",
    octuple_version: Literal["v2", "v3"] = "v2",
) -> dict:
    """Render static symbolic equation + same-scene 8-equation bank + 8 settled candidate trays for E_Sym2Phys."""
    c = _arith_result(op, a, b)
    op_gid = GLYPH_PLUS if op == "+" else GLYPH_MINUS
    for attempt in range(6):
        rng = np.random.default_rng(seed * 1009 + 281 + attempt * 9973)
        scene, phys = sample_sym_scene(rng, CFG, include_glyph=True)
        style = sample_glyph_style(rng, font_split=font_split, jitter=True)
        tex = make_glyph_textures(style, include_ops=True)
        free_box_xys = _cell_xy_grid(scene.box, rng, 9)

        if size_mode == "size_opposed":
            objs, big_ids, small_ids = _build_mixed_hopper(rng, scene)
            rng.shuffle(big_ids); rng.shuffle(small_ids)
        else:
            objs, by_tier = _build_area_matched_hopper(rng, scene)

        eq_sched = [(0.0, 1.0, a), (1.0, 2.0, op_gid), (2.0, 3.0, b), (3.0, 6.0, GLYPH_EQ)]
        r_eq = SymWorldRenderer(
            scene, [], phys, cfg=CFG, sign_schedule=[],
            show_glyph_plaque=True, glyph_schedule=eq_sched, glyph_textures=tex,
        )
        try:
            fr_eq, _, _ = r_eq.render_clip()
        finally:
            r_eq.close()

        oct_base = EQ_OCTUPLE_V3 if octuple_version == "v3" else EQ_OCTUPLE_BASE
        oct_eqs = list(oct_base)
        oct_eqs[c - 1] = (op, a, b)
        eq_ctx, s0_frame, digit_1_frame, digit_2_frame = _render_eq_ctx_slots(scene, phys, tex, oct_eqs)
        sign_cands = render_sign_candidates(scene, [], phys, cfg=CFG)[:, 0]

        obj_by_id = {o.id: o for o in objs}
        cand_list: list[list[ObjectSpec]] = []
        for k in range(1, 9):
            chosen_ids = (big_ids[:k] if k <= 4 else small_ids[:k]) if size_mode == "size_opposed" else _area_matched_recipe(by_tier, k)
            used = set(chosen_ids)
            c_objs = [_place_obj(obj_by_id[cid], "box", free_box_xys[j], scene) for j, cid in enumerate(chosen_ids)]
            for o in objs:
                if o.id not in used:
                    c_objs.append(o)
            cand_list.append(c_objs)

        box_cands, cand_areas = render_box_candidates(scene, cand_list, phys, cfg=CFG, sign_id=0)
        return {
            "seed": seed, "op": op, "a": a, "b": b, "c": c, "size_mode": size_mode,
            "font_split": font_split, "font_file": style["font_file"],
            "frames_eq": fr_eq[:24], "eq_ctx": eq_ctx,
            "s0_frame": s0_frame, "digit_1_frame": digit_1_frame, "digit_2_frame": digit_2_frame,
            "sign_candidates": sign_cands, "box_candidates": box_cands[:, 0],
            "box_tokens": tray_token_mask(scene.camera, scene.box),
            "sign_tokens": sign_token_mask(scene.camera),
            "glyph_tokens": glyph_token_mask(scene.camera),
            "cand_areas_px": cand_areas,
            "oct_ops": [eq[0] for eq in oct_eqs],
        }
    raise RuntimeError(f"E_Sym2Phys failed physics (seed={seed}, {a}{op}{b})")


def _worker_train(task: tuple[str, int, int]) -> tuple[int, bytes, dict]:
    arm_kind, seed, idx = task
    for salt in range(6):
        s_eff = seed if salt == 0 else seed + 1_000_000 * salt
        try:
            rng = np.random.default_rng(s_eff * 101 + 37)
            if arm_kind == "direct_eq":
                op: Literal["+", "-"] = "+" if idx % 2 == 0 else "-"
                pairs = TRAIN_ADD if op == "+" else TRAIN_SUB
                a, b = pairs[(idx // 2) % len(pairs)]
                fr, meta = render_sym_arith_episode(
                    s_eff, op=op, a=a, b=b, ordered=True, font_split="A", mode="pure", direct_no_sign=True,
                )
                return seed, _pack_frames(fr), {
                    "kind": "direct_eq", "op": op, "a": a, "b": b, "c": meta["c"],
                    "n_objects": 0, "sign_always_zero": True, "font_split": "A",
                    "font_file": meta["font_file"], "retries": salt,
                }

            ordered = arm_kind == "grounded_ordered"
            # Stratified 20-clip mix: 7/20 (35%) phys_arith, 9/20 (45%) sym_arith, 3/20 (15%) list_bwd, 1/20 (5%) list_fwd
            block, slot = idx // 20, idx % 20
            if slot < 7:
                p_idx = block * 7 + slot
                op = "+" if (p_idx % 2 == 0) else "-"
                pairs = TRAIN_ADD if op == "+" else TRAIN_SUB
                a, b = pairs[int(rng.integers(0, len(pairs)))]
                with_glyph = bool((p_idx // 2) % 2 == 0)
                nohint = rng.random() < 0.30
                u_sz = rng.random()
                smode: Literal["area_matched", "size_opposed", "size_matched"] = (
                    "area_matched" if u_sz < 0.50 else ("size_opposed" if u_sz < 0.80 else "size_matched")
                )
                fr, meta = render_phys_arith_episode(
                    s_eff, op=op, a=a, b=b, ordered=ordered, size_mode=smode,
                    with_glyph=with_glyph, nohint=nohint, font_split="A",
                )
                return seed, _pack_frames(fr), {
                    "kind": "phys_arith", "op": op, "a": a, "b": b, "c": meta["c"],
                    "size_mode": smode, "with_glyph": with_glyph, "nohint": nohint,
                    "ordered": ordered, "font_split": "A", "font_file": meta["font_file"], "retries": salt,
                }
            if slot < 16:
                s_idx = block * 9 + (slot - 7)
                op = "+" if (s_idx % 2 == 0) else "-"
                pairs = TRAIN_ADD if op == "+" else TRAIN_SUB
                a, b = pairs[int(rng.integers(0, len(pairs)))]
                sym_mode: Literal["pure", "counton"] = "pure" if ((s_idx // 2) % 2 == 0) else "counton"
                fr, meta = render_sym_arith_episode(
                    s_eff, op=op, a=a, b=b, ordered=ordered, font_split="A", mode=sym_mode, direct_no_sign=False,
                )
                return seed, _pack_frames(fr), {
                    "kind": "sym_arith", "op": op, "a": a, "b": b, "c": meta["c"],
                    "mode": sym_mode, "ordered": ordered, "n_objects": 0,
                    "font_split": "A", "font_file": meta["font_file"], "retries": salt,
                }
            if slot < 19:
                fr, meta = render_list_bwd_episode(s_eff, ordered=ordered, allow_bg_objects=True)
                return seed, _pack_frames(fr), {
                    "kind": "list_bwd", "ordered": ordered, "seq": meta["seq"], "retries": salt,
                }
            fr, meta = render_list_episode(s_eff, ordered=ordered, allow_bg_objects=True)
            return seed, _pack_frames(fr), {
                "kind": "list_fwd", "ordered": ordered, "seq": meta["seq"], "retries": salt,
            }
        except RuntimeError:
            continue
    raise RuntimeError(f"stage4 train seed {seed} ({arm_kind}) failed")


def _generate_train_wds(out_dir: str, arm_kind: str, start: int, stop: int, workers: int) -> dict:
    enable_cpu_egl()
    os.makedirs(os.path.join(out_dir, "train", "possible"), exist_ok=True)
    n_total = stop - start
    check_disk(out_dir, n_total * 180_000)

    writer = wds.ShardWriter(
        os.path.join(out_dir, "train", "possible", "shard-%06d.tar"),
        maxsize=2_000_000_000, maxcount=1000, verbose=0,
    )
    tasks = [(arm_kind, s, i) for i, s in enumerate(range(start, stop))]
    t0 = last = time.monotonic()
    counts: dict[str, int] = {}
    ctx = mp.get_context("spawn")
    done = 0
    try:
        with ctx.Pool(workers) as pool:
            for seed, b_fr, info in pool.imap(_worker_train, tasks, chunksize=8):
                done += 1
                counts[info["kind"]] = counts.get(info["kind"], 0) + 1
                meta_b = json.dumps({**info, "seed": seed}).encode()
                writer.write({"__key__": f"stage4-{arm_kind}-{seed:09d}", "clip.npz": b_fr, "meta.json": meta_b})
                now = time.monotonic()
                if now - last > 30 or done == n_total:
                    last = now
                    print(f"[stage4-{arm_kind}] {done}/{n_total} ({done / (now - t0):.1f} clips/s) {counts}", flush=True)
    finally:
        writer.close()
    manifest = {"arm_kind": arm_kind, "seeds": [start, stop], "total": done, "counts": counts}
    with open(os.path.join(out_dir, f"manifest-stage4-{arm_kind}.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


def _worker_eval(task: tuple[str, int, dict]) -> tuple[str, int, dict]:
    sub, idx, spec = task
    seed = spec["seed"]
    if sub == "esymarith":
        _, meta = render_sym_arith_episode(
            seed, op=spec["op"], a=spec["a"], b=spec["b"], ordered=True,
            font_split=spec["font_split"], mode="pure", direct_no_sign=False,
            with_candidates=True, with_op_audit=spec.get("with_op_audit", False),
        )
        return sub, idx, {**meta, "seed": seed, "group": spec["group"]}
    if sub == "ephysarith":
        fr, meta = render_phys_arith_episode(
            seed, op=spec["op"], a=spec["a"], b=spec["b"], ordered=True,
            size_mode=spec["size_mode"], with_glyph=False, nohint=False,
            font_split=spec["font_split"], with_candidates=True,
        )
        return sub, idx, {**meta, "frames": fr, "seed": seed, "group": spec["group"]}
    if sub == "esym2phys":
        out = render_sym2phys_eval(
            seed, op=spec["op"], a=spec["a"], b=spec["b"],
            size_mode=spec["size_mode"], font_split=spec["font_split"],
            octuple_version=spec.get("octuple_version", "v2"),
        )
        return sub, idx, {**out, "group": spec["group"]}
    if sub == "eretention":
        rt = spec["rtype"]
        if rt == "list_fwd":
            fr, meta = render_list_episode(seed, ordered=True, target_end=spec["k"], force_tail_slots67=True, with_candidates=True)
            return sub, idx, {
                "seed": seed, "rtype": rt, "target_end": spec["k"], "font_split": "NA", "font_file": "NA",
                "frames": fr, "sign_candidates": meta["sign_candidates"][:, 0], "sign_tokens": meta["sign_tokens"],
            }
        if rt == "list_bwd":
            fr, meta = render_list_bwd_episode(seed, ordered=True, target_end=spec["k"], force_tail_slots67=True, with_candidates=True)
            return sub, idx, {
                "seed": seed, "rtype": rt, "target_end": spec["k"], "font_split": "NA", "font_file": "NA",
                "frames": fr, "sign_candidates": meta["sign_candidates"], "sign_tokens": meta["sign_tokens"],
            }
        direction: Literal["sign2glyph", "glyph2sign"] = "sign2glyph" if rt == "s2g_b" else "glyph2sign"
        fr, meta = render_glyph_pair_episode(
            seed, k=spec["k"], direction=direction, font_split="B", jitter=True, delay=False, with_candidates=True,
        )
        out = {
            "seed": seed, "rtype": rt, "k": spec["k"], "font_split": "B", "font_file": meta["font_file"],
            "frames": fr, "sign_tokens": meta["sign_tokens"], "glyph_tokens": meta["glyph_tokens"],
        }
        if direction == "sign2glyph":
            out["glyph_candidates"] = meta["glyph_candidates"]
        else:
            out["sign_candidates"] = meta["sign_candidates"]
        return sub, idx, out
    raise ValueError(sub)


def _save_stage4_preview(out_eval: str, tar_path: str, records: dict) -> None:
    """Create preview_stage4_arith.png: Font A 1..8+-=, Font B 1..8+-=, and 4 task frames."""
    with tarfile.open(tar_path, "r") as tf:
        def _load_npz(rel: str):
            raw = tf.extractfile(rel).read()
            return np.load(io.BytesIO(raw))

        fa_row = next(r for r in records["esymarith"] if r["font_split"] == "A" and r.get("has_op_audit"))
        fb_row = next(r for r in records["esymarith"] if r["font_split"] == "B" and r.get("has_op_audit"))
        d_fa = _load_npz(fa_row["file"])
        d_fb = _load_npz(fb_row["file"])
        d_pa = _load_npz(next(r["file"] for r in records["ephysarith"] if r["op"] == "+"))
        d_ps = _load_npz(next(r["file"] for r in records["ephysarith"] if r["op"] == "-"))
        d_s2p = _load_npz(records["esym2phys"][0]["file"])
        d_lb = _load_npz(next(r["file"] for r in records["eretention"] if r["rtype"] == "list_bwd"))

    def _crop_row(cands_0_11, gm):
        mask = np.kron(gm, np.ones((CFG.patch, CFG.patch), dtype=bool))
        ys, xs = np.where(mask)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        tiles = [np.asarray(Image.fromarray(cands_0_11[k, y0:y1, x0:x1]).resize((58, 58), Image.NEAREST)) for k in range(1, 12)]
        return np.concatenate(tiles, 1)  # 11 * 58 = 638 wide

    row_a = _crop_row(d_fa["audit_glyphs_0_11"], d_fa["glyph_tokens"])
    row_b = _crop_row(d_fb["audit_glyphs_0_11"], d_fb["glyph_tokens"])
    w = row_a.shape[1]  # 638
    fr_tiles = [d_pa["frames"][28], d_ps["frames"][28], d_s2p["frames_eq"][6], d_fb["frames_pure"][28], d_lb["frames"][28]]
    strip = np.concatenate(fr_tiles, 1)  # 5 * 128 = 640 wide
    if strip.shape[1] > w:
        strip = strip[:, :w]
    sheet = np.concatenate([row_a, row_b, strip], 0)
    Image.fromarray(sheet).save(os.path.join(out_eval, "preview_stage4_arith.png"))


def _scaled_count(base: int, scale: float) -> int:
    return max(1, int(round(base * scale)))


def generate_eval(out_eval: str, eval_seed_start: int, workers: int, eval_scale: float = 1.0) -> dict:
    """Generate frozen stage4_eval_128 packed as stage4_eval_128.tar + manifest.json + preview PNG."""
    enable_cpu_egl()
    items_dir = os.path.join(out_eval, "items")
    if os.path.exists(items_dir):
        shutil.rmtree(items_dir)
    os.makedirs(items_dir, exist_ok=True)
    tasks: list[tuple[str, int, dict]] = []
    s = eval_seed_start

    # 1. E_SymArith: 548 Font_B + 76 Font_A = 624 at scale=1.0
    sym_groups_b = [
        ("trained_add", "+", TRAIN_ADD, _scaled_count(8, eval_scale)),
        ("trained_sub", "-", TRAIN_SUB, _scaled_count(8, eval_scale)),
        ("heldout_add", "+", HELD_ADD, _scaled_count(20, eval_scale)),
        ("heldout_sub", "-", HELD_SUB, _scaled_count(20, eval_scale)),
        ("unseen_add_78", "+", UNSEEN_ADD_78, _scaled_count(12, eval_scale)),
        ("unseen_sub_78", "-", UNSEEN_SUB_78, _scaled_count(8, eval_scale)),
    ]
    sym_groups_a = [
        ("trained_add", "+", TRAIN_ADD, _scaled_count(2, eval_scale)),
        ("heldout_add", "+", HELD_ADD, _scaled_count(4, eval_scale)),
        ("heldout_sub", "-", HELD_SUB, _scaled_count(4, eval_scale)),
        ("unseen_add_78", "+", UNSEEN_ADD_78, _scaled_count(2, eval_scale)),
    ]
    sym_idx = 0
    for fs, specs in (("B", sym_groups_b), ("A", sym_groups_a)):
        audit_target = max(12, _scaled_count(32, eval_scale))
        added_audit = 0
        for grp, op, pairs, rep in specs:
            for r_i in range(rep):
                for a, b in pairs:
                    use_audit = added_audit < audit_target and (r_i == 0 or added_audit < audit_target)
                    tasks.append(("esymarith", sym_idx, {
                        "seed": s, "op": op, "a": a, "b": b, "font_split": fs,
                        "group": grp, "with_op_audit": use_audit,
                    }))
                    if use_audit:
                        added_audit += 1
                    sym_idx += 1; s += 1

    # 2. E_PhysArith: Font_B, area_matched & size_opposed across all 6 pair groups (192 at scale=1.0)
    phys_specs = [
        ("trained_add", "+", TRAIN_ADD[:8], _scaled_count(2, eval_scale)),
        ("trained_sub", "-", TRAIN_SUB[:8], _scaled_count(2, eval_scale)),
        ("heldout_add", "+", HELD_ADD, _scaled_count(4, eval_scale)),
        ("heldout_sub", "-", HELD_SUB, _scaled_count(4, eval_scale)),
        ("unseen_add_78", "+", UNSEEN_ADD_78[:8], _scaled_count(2, eval_scale)),
        ("unseen_sub_78", "-", UNSEEN_SUB_78[:8], _scaled_count(2, eval_scale)),
    ]
    phys_idx = 0
    for smode in ("area_matched", "size_opposed"):
        for grp, op, pairs, rep in phys_specs:
            for _ in range(rep):
                for a, b in pairs:
                    tasks.append(("ephysarith", phys_idx, {
                        "seed": s, "op": op, "a": a, "b": b, "size_mode": smode,
                        "font_split": "B", "group": grp,
                    }))
                    phys_idx += 1; s += 1

    # 3. E_Sym2Phys: Font_B spanning c=1..8 via heldout & unseen pairs (64 at scale=1.0)
    s2p_pairs = [
        ("heldout_sub", "-", 5, 4), ("heldout_sub", "-", 5, 3), ("heldout_sub", "-", 6, 3), ("heldout_sub", "-", 6, 2),
        ("heldout_add", "+", 2, 3), ("heldout_add", "+", 3, 3), ("unseen_add_78", "+", 3, 4), ("unseen_add_78", "+", 4, 4),
    ]
    s2p_rep = _scaled_count(4, eval_scale)
    s2p_idx = 0
    for smode in ("area_matched", "size_opposed"):
        for _ in range(s2p_rep):
            for grp, op, a, b in s2p_pairs:
                tasks.append(("esym2phys", s2p_idx, {
                    "seed": s, "op": op, "a": a, "b": b, "size_mode": smode, "font_split": "B", "group": grp,
                }))
                s2p_idx += 1; s += 1

    # 4. E_Retention: list_fwd (2..8), list_bwd (1..7), S2G_B (1..8), G2S_B (1..8)
    ret_idx = 0
    n_lf = _scaled_count(12, eval_scale)
    n_sg = _scaled_count(8, eval_scale)
    for k in range(2, 9):
        for _ in range(n_lf):
            tasks.append(("eretention", ret_idx, {"seed": s, "rtype": "list_fwd", "k": k}))
            ret_idx += 1; s += 1
    for k in range(1, 8):
        for _ in range(n_lf):
            tasks.append(("eretention", ret_idx, {"seed": s, "rtype": "list_bwd", "k": k}))
            ret_idx += 1; s += 1
    for rt in ("s2g_b", "g2s_b"):
        for k in range(1, 9):
            for _ in range(n_sg):
                tasks.append(("eretention", ret_idx, {"seed": s, "rtype": rt, "k": k}))
                ret_idx += 1; s += 1

    records: dict[str, list[dict]] = {"esymarith": [], "ephysarith": [], "esym2phys": [], "eretention": []}
    ctx = mp.get_context("spawn")
    t0 = time.monotonic()
    tar_path = os.path.join(out_eval, "stage4_eval_128.tar")
    with ctx.Pool(workers) as pool, tarfile.open(tar_path, "w") as tf:
        for sub, idx, data in pool.imap(_worker_eval, tasks, chunksize=4):
            fname = f"{sub}_{idx:04d}.npz"
            rel = os.path.join("items", fname)
            meta_row: dict = {
                "id": f"{sub}_{idx:04d}", "file": rel, "seed": int(data["seed"]),
                "font_split": data["font_split"], "font_file": data["font_file"],
            }
            buf = io.BytesIO()
            if sub == "esymarith":
                save_kw = dict(
                    frames_pure=data["frames_pure"], frames_trace=data["frames_trace"],
                    op_probe_frames=data["op_probe_frames"], s0_frame=data["s0_frame"],
                    glyph_candidates=data["glyph_candidates"], sign_candidates=data["sign_candidates"],
                    sign_tokens=data["sign_tokens"], glyph_tokens=data["glyph_tokens"],
                )
                has_audit = "audit_glyphs_0_11" in data
                if has_audit:
                    save_kw["audit_glyphs_0_11"] = data["audit_glyphs_0_11"]
                    meta_row.update({
                        "has_op_audit": True,
                        "glyph_ink_fracs": [float(x) for x in data["glyph_ink_fracs"]],
                        "min_l2_tok": float(data["min_l2_tok"]),
                        "min_l2_plq": float(data["min_l2_plq"]),
                    })
                np.savez_compressed(buf, **save_kw)
                meta_row.update({
                    "group": data["group"], "op": data["op"], "a": int(data["a"]),
                    "b": int(data["b"]), "c": int(data["c"]),
                })
            elif sub == "ephysarith":
                np.savez_compressed(
                    buf, frames=data["frames"], frames_nohint=data["frames_nohint"],
                    sign_candidates=data["sign_candidates"], glyph_ctx=data["glyph_ctx"],
                    sign_tokens=data["sign_tokens"], glyph_tokens=data["glyph_tokens"], box_tokens=data["box_tokens"],
                )
                meta_row.update({
                    "group": data["group"], "op": data["op"], "a": int(data["a"]), "b": int(data["b"]), "c": int(data["c"]),
                    "size_mode": data["size_mode"], "box_obj_area_px": int(data["box_obj_area_px"]),
                    "transfer_duration_s": float(data["transfer_duration_s"]),
                })
            elif sub == "esym2phys":
                np.savez_compressed(
                    buf, frames_eq=data["frames_eq"], eq_ctx=data["eq_ctx"],
                    s0_frame=data["s0_frame"], digit_1_frame=data["digit_1_frame"],
                    digit_2_frame=data["digit_2_frame"], sign_candidates=data["sign_candidates"],
                    box_candidates=data["box_candidates"], box_tokens=data["box_tokens"],
                    sign_tokens=data["sign_tokens"], glyph_tokens=data["glyph_tokens"],
                )
                meta_row.update({
                    "group": data["group"], "op": data["op"], "a": int(data["a"]), "b": int(data["b"]), "c": int(data["c"]),
                    "size_mode": data["size_mode"], "cand_areas_px": [int(x) for x in data["cand_areas_px"]],
                    "oct_ops": list(data["oct_ops"]),
                })
            else:
                save_kw = dict(frames=data["frames"], sign_tokens=data["sign_tokens"])
                for key in ("sign_candidates", "glyph_candidates", "glyph_tokens"):
                    if key in data:
                        save_kw[key] = data[key]
                np.savez_compressed(buf, **save_kw)
                meta_row["rtype"] = data["rtype"]
                if "target_end" in data:
                    meta_row["target_end"] = int(data["target_end"])
                if "k" in data:
                    meta_row["k"] = int(data["k"])

            raw_bytes = buf.getvalue()
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(raw_bytes)
            tf.addfile(ti, io.BytesIO(raw_bytes))
            records[sub].append(meta_row)

    shutil.rmtree(items_dir, ignore_errors=True)
    for k in records:
        records[k].sort(key=lambda r: r["id"])
    summary = {"eval_seed_start": eval_seed_start, "archive": "stage4_eval_128.tar", **records}
    with open(os.path.join(out_eval, "manifest.json"), "w") as f:
        json.dump(summary, f, indent=1)

    _save_stage4_preview(out_eval, tar_path, records)
    print(f"[stage4-eval] packed {sum(len(v) for v in records.values())} items into {tar_path} in {time.monotonic() - t0:.1f}s", flush=True)
    return summary


def generate_sym2phys_v3_eval(out_eval: str, eval_seed_start: int = 580_000, workers: int = 24, reps: int = 4) -> dict:
    """Generate operator-balanced E_Sym2Phys v3 eval set (exact 0.000 polarity corr with c=1..8)."""
    enable_cpu_egl()
    os.makedirs(out_eval, exist_ok=True)
    s2p_groups = {
        ("-", 5, 4): "heldout_sub", ("+", 1, 1): "trained_add", ("+", 1, 2): "trained_add", ("-", 6, 2): "heldout_sub",
        ("+", 2, 3): "heldout_add", ("-", 7, 1): "unseen_sub_78", ("-", 8, 1): "unseen_sub_78", ("+", 4, 4): "unseen_add_78",
    }
    tasks: list[tuple[str, int, dict]] = []
    s = eval_seed_start
    idx = 0
    for smode in ("area_matched", "size_opposed"):
        for _ in range(reps):
            for op, a, b in EQ_OCTUPLE_V3:
                tasks.append(("esym2phys", idx, {
                    "seed": s, "op": op, "a": a, "b": b, "size_mode": smode,
                    "font_split": "B", "group": s2p_groups[(op, a, b)], "octuple_version": "v3",
                }))
                idx += 1; s += 1

    records: dict[str, list[dict]] = {"esymarith": [], "ephysarith": [], "esym2phys": [], "eretention": []}
    ctx = mp.get_context("spawn")
    tar_path = os.path.join(out_eval, "stage4_eval_128.tar")
    t0 = time.monotonic()
    with ctx.Pool(workers) as pool, tarfile.open(tar_path, "w") as tf:
        for sub, ridx, data in pool.imap(_worker_eval, tasks, chunksize=4):
            rel = os.path.join("items", f"{sub}_{ridx:04d}.npz")
            buf = io.BytesIO()
            np.savez_compressed(
                buf, frames_eq=data["frames_eq"], eq_ctx=data["eq_ctx"],
                s0_frame=data["s0_frame"], digit_1_frame=data["digit_1_frame"],
                digit_2_frame=data["digit_2_frame"], sign_candidates=data["sign_candidates"],
                box_candidates=data["box_candidates"], box_tokens=data["box_tokens"],
                sign_tokens=data["sign_tokens"], glyph_tokens=data["glyph_tokens"],
            )
            raw_bytes = buf.getvalue()
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(raw_bytes)
            tf.addfile(ti, io.BytesIO(raw_bytes))
            records[sub].append({
                "id": f"{sub}_{ridx:04d}", "file": rel, "seed": int(data["seed"]),
                "font_split": data["font_split"], "font_file": data["font_file"],
                "group": data["group"], "op": data["op"], "a": int(data["a"]), "b": int(data["b"]), "c": int(data["c"]),
                "size_mode": data["size_mode"], "cand_areas_px": [int(x) for x in data["cand_areas_px"]],
                "oct_ops": list(data["oct_ops"]),
            })
    records["esym2phys"].sort(key=lambda r: r["id"])
    summary = {"eval_seed_start": eval_seed_start, "octuple_version": "v3", "archive": "stage4_eval_128.tar", **records}
    with open(os.path.join(out_eval, "manifest.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"[stage4-sym2phys-v3] packed {len(records['esym2phys'])} items into {tar_path} in {time.monotonic() - t0:.1f}s", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser(prog="jepagen.stage4")
    ap.add_argument("--out-ordered", default="/mnt/data/jepamath/stage4_grounded_ordered_128")
    ap.add_argument("--out-homesign", default="/mnt/data/jepamath/stage4_homesign_128")
    ap.add_argument("--out-direct", default="/mnt/data/jepamath/stage4_direct_eq_128")
    ap.add_argument("--out-eval", default="/mnt/data/jepamath/stage4_eval_128")
    ap.add_argument("--out-sym2phys-v3", default="/mnt/data/jepamath/stage4v3_sym2phys_eval_128")
    ap.add_argument("--eval-seed-start", type=int, default=560_000)
    ap.add_argument("--eval-scale", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--only", choices=("ordered", "homesign", "direct", "eval", "sym2phys_v3"), default=None)
    a = ap.parse_args()

    if a.only in (None, "eval"):
        generate_eval(a.out_eval, a.eval_seed_start, a.workers, eval_scale=a.eval_scale)
    if a.only == "sym2phys_v3":
        generate_sym2phys_v3_eval(a.out_sym2phys_v3, workers=a.workers)
    if a.only in (None, "ordered"):
        _generate_train_wds(a.out_ordered, "grounded_ordered", 500_000, 512_000, a.workers)
    if a.only in (None, "homesign"):
        _generate_train_wds(a.out_homesign, "homesign", 520_000, 532_000, a.workers)
    if a.only in (None, "direct"):
        _generate_train_wds(a.out_direct, "direct_eq", 540_000, 552_000, a.workers)


if __name__ == "__main__":
    main()
