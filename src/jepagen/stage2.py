"""Stage 2 dataset and evaluation suite generator (Ordered Count vs. Spaepen Scrambled Control & Wynn Give-N).

Pure-CPU MuJoCo rendering via symworld.enable_cpu_egl() (0% GPU usage).
Disjoint seeds:
  - Training (stage2_ordered_128 + stage2_scrambled_128): seeds [200000, 216000) -> 16,000 clips each
    * 15% (2,400): List Recitation (box empty; ordered ascending vs scrambled permutations of 4..8 signs)
    * 45% (7,200): Point-and-Count (N in 1..6; 50% size_matched / 50% area_matched; zero S_N leak in slots 0..5)
    * 40% (6,400): Give-N (N in 1..6; 50% size_matched / 50% area_matched_pool; rendered once and shared)
  - Evaluation (stage2_eval_128): seeds [300000, ...) -> 160 E-List + 480 E-Count + 320 E-GiveN = 960 items
"""

from __future__ import annotations

import argparse
import io
import json
import math
import multiprocessing as mp
import os
import time
from typing import Literal

from .symworld import (  # sets CPU Mesa EGL env vars before MuJoCo
    SIGN_CODES, SymSceneConfig, SymWorldRenderer, _cell_xy_grid, _hsv, _small_hopper_grid,
    enable_cpu_egl, render_box_candidates, render_sign_candidates, sample_radii, sample_sym_scene,
    sample_tray_objects, sign_token_mask, tray_token_mask,
)
from .sampler import _size_for, _volume, _z_extent  # noqa: E402
from .shards import check_disk  # noqa: E402
from .spec import ObjectSpec, Scene, Transfer  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import webdataset as wds  # noqa: E402

CFG = SymSceneConfig()


def _pack_frames(frames: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, frames=frames)
    return buf.getvalue()


def _mixed_hopper_positions(tray, rng: np.random.Generator) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Return (4 corner positions for BIG objects, 8 cross/inner positions for SMALL objects) in hopper with >=21 mm clearance."""
    cx, cy = tray.center
    big_pts = [(cx - 0.112, cy - 0.112), (cx + 0.112, cy - 0.112),
               (cx - 0.112, cy + 0.112), (cx + 0.112, cy + 0.112)]
    small_pts = [
        (cx, cy - 0.125), (cx, cy + 0.125), (cx - 0.125, cy), (cx + 0.125, cy),
        (cx, cy - 0.042), (cx, cy + 0.042), (cx - 0.042, cy), (cx + 0.042, cy),
    ]
    big_jit = [(float(x + rng.uniform(-0.003, 0.003)), float(y + rng.uniform(-0.003, 0.003))) for x, y in big_pts]
    small_jit = [(float(x + rng.uniform(-0.004, 0.004)), float(y + rng.uniform(-0.004, 0.004))) for x, y in small_pts]
    rng.shuffle(big_jit)
    rng.shuffle(small_jit)
    return big_jit, small_jit


def _pick_scene_colors(rng: np.random.Generator, avoid_rgba, n: int) -> tuple[list[tuple], list[str]]:
    """Shared v4b-style palette & shapes so candidate sets share the scene's object appearance."""
    pal_mode = str(rng.choice(["random", "single", "two"]))
    hues = [float(rng.uniform(0, 1)) for _ in range(2)]
    shapes = ("sphere", "box", "cylinder")
    cols, shs = [], []
    for _ in range(n):
        shs.append(str(rng.choice(shapes)))
        col = (0.8, 0.2, 0.2, 1.0)
        for _a in range(60):
            if pal_mode == "single":
                col = _hsv(rng, (0.50, 0.88), (0.60, 0.94), hues[0])
            elif pal_mode == "two":
                col = _hsv(rng, (0.50, 0.88), (0.60, 0.94), hues[int(rng.integers(0, 2))])
            else:
                col = _hsv(rng, (0.48, 0.90), (0.60, 0.95))
            if float(np.linalg.norm(np.subtract(col[:3], avoid_rgba[:3]))) >= 0.25:
                break
        cols.append(col)
    return cols, shs


def _build_mixed_hopper(rng: np.random.Generator, scene: Scene, big_r: tuple[float, float] = (0.047, 0.051),
                        small_r: tuple[float, float] = (0.0125, 0.0145), start_id: int = 0) -> tuple[list[ObjectSpec], list[int], list[int]]:
    """Populate hopper with 4 BIG + 8 SMALL objects (12 total, N-independent) -> (objects, big_ids, small_ids)."""
    big_xy, small_xy = _mixed_hopper_positions(scene.hopper, rng)
    cols, shs = _pick_scene_colors(rng, scene.hopper.color, 12)
    objs, big_ids, small_ids = [], [], []
    oid = start_id
    for idx, (x, y) in enumerate(big_xy):
        r = float(rng.uniform(*big_r))
        sh = shs[idx]
        sz = _size_for(sh, r)
        z = scene.hopper.wall_thickness + _z_extent(sh, sz) + 0.002
        objs.append(ObjectSpec(id=oid, shape=sh, size=sz, color=cols[idx],
                               mass=max(0.03, 1200.0 * _volume(sh, sz)), start_region="hopper", start_pos=(x, y, z)))
        big_ids.append(oid)
        oid += 1
    for j, (x, y) in enumerate(small_xy):
        r = float(rng.uniform(*small_r))
        sh = shs[4 + j]
        sz = _size_for(sh, r)
        z = scene.hopper.wall_thickness + _z_extent(sh, sz) + 0.002
        objs.append(ObjectSpec(id=oid, shape=sh, size=sz, color=cols[4 + j],
                               mass=max(0.02, 1200.0 * _volume(sh, sz)), start_region="hopper", start_pos=(x, y, z)))
        small_ids.append(oid)
        oid += 1
    return objs, big_ids, small_ids


def _build_area_matched_hopper(rng: np.random.Generator, scene: Scene,
                               start_id: int = 0) -> tuple[list[ObjectSpec], dict[str, list[int]]]:
    """Fixed 14-object hopper (1 XL + 2 L + 3 M + 8 S) so slot-0 hopper gives ZERO N leakage for Give-N."""
    pts = _small_hopper_grid(scene.hopper, rng, 14)
    cols, shs = _pick_scene_colors(rng, scene.hopper.color, 14)
    tiers = [("XL", 0.046)] * 1 + [("L", 0.033)] * 2 + [("M", 0.0265)] * 3 + [("S", 0.0175)] * 8
    objs: list[ObjectSpec] = []
    by_tier: dict[str, list[int]] = {"XL": [], "L": [], "M": [], "S": []}
    oid = start_id
    for idx, ((x, y), (tier, r0)) in enumerate(zip(pts, tiers)):
        r = float(r0 * rng.uniform(0.96, 1.04))
        sh = shs[idx]
        sz = _size_for(sh, r)
        z = scene.hopper.wall_thickness + _z_extent(sh, sz) + 0.002
        objs.append(ObjectSpec(
            id=oid, shape=sh, size=sz, color=cols[idx],
            mass=max(0.02, 1200.0 * _volume(sh, sz)), start_region="hopper", start_pos=(x, y, z),
        ))
        by_tier[tier].append(oid)
        oid += 1
    return objs, by_tier


def _area_matched_recipe(by_tier: dict[str, list[int]], k: int) -> list[int]:
    """Pick k object IDs from the 14-object tiered pool so total box area stays nearly flat across k=1..8."""
    recipes = {
        1: by_tier["XL"][:1],
        2: by_tier["L"][:2],
        3: by_tier["M"][:3],
        4: by_tier["M"][:2] + by_tier["S"][:2],
        5: by_tier["M"][:1] + by_tier["S"][:4],
        6: by_tier["S"][:6],
        7: by_tier["S"][:7],
        8: by_tier["S"][:8],
    }
    return recipes[k]


def _episode_kind(idx: int) -> Literal["list", "count", "given"]:
    """Deterministic 20-clip stratified cycle: 4/20 (20%) list, 8/20 (40%) count, 8/20 (40%) given."""
    r = idx % 20
    if r < 4:
        return "list"
    if r < 12:
        return "count"
    return "given"


def _list_sequence(rng: np.random.Generator, seed: int, ordered: bool, target_end: int | None = None,
                   force_tail_slots67: bool = False) -> tuple[list[tuple[float, float, int]], dict]:
    """Generate a List Recitation sign_schedule and metadata."""
    if target_end is not None:
        # Eval mode: predict S_{target_end} in slots 6..7 from prefix ending at slot 5
        L = min(5, target_end - 1)
        seq = list(range(target_end - L, target_end + 1))  # ends with target_end, length L+1
        start_slot = 6 - L
        sched = [(float(start_slot + i), float(start_slot + i + 1), seq[i]) for i in range(L)]
        if force_tail_slots67:
            sched.append((6.0, 8.0, seq[-1]))
        else:
            sched.append((6.0, 7.0, seq[-1]))
        return sched, {"seq": seq, "start_slot": start_slot, "target_end": target_end}

    # Training mode: uniform coverage of transitions S_k -> S_{k+1} (including L=2,3); 50% align final sign to slots 6..7
    L = int(rng.integers(2, 9))
    start_val = ((seed + int(rng.integers(0, 8))) % (9 - L)) + 1
    if ordered:
        seq = list(range(start_val, start_val + L))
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


def render_list_episode(seed: int, ordered: bool, target_end: int | None = None,
                        force_tail_slots67: bool = False, with_candidates: bool = False,
                        allow_bg_objects: bool = True) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed * 1009 + (11 if ordered else 29))
    scene, phys = sample_sym_scene(rng, CFG)
    sched, info = _list_sequence(rng, seed, ordered, target_end=target_end, force_tail_slots67=force_tail_slots67)

    use_bg = (target_end is None) and allow_bg_objects and (rng.random() < 0.5)
    if use_bg and sched and sched[0][0] > 0.0:
        sched = [(0.0, sched[0][1], sched[0][2]), *sched[1:]]
        info = {**info, "start_slot": 0}
    frames = None
    sm = bm = None
    n_box = n_hop = 0
    if use_bg:
        # Break empty-box context gate with N-independent static objects (claw idle at home)
        for attempt in range(4):
            rng_bg = np.random.default_rng(seed * 1009 + (11 if ordered else 29) + 50000 + attempt * 9973)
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
            raise RuntimeError(f"List Recitation bg-object physics failed after retries (seed={seed})")
    else:
        r = SymWorldRenderer(scene, [], phys, cfg=CFG, sign_schedule=sched)
        try:
            frames, _, nfin = r.render_clip()
            sm = sign_token_mask(scene.camera)
            bm = tray_token_mask(scene.camera, scene.box)
        finally:
            r.close()
        assert nfin == 0

    meta = {
        "task": "list", "mode": "ordered" if ordered else "scrambled", "seed": seed, **info,
        "bg_box_n": n_box, "bg_hop_n": n_hop, "sign_tokens": sm, "box_tokens": bm,
    }
    if with_candidates:
        meta["sign_candidates"] = render_sign_candidates(scene, [], phys, cfg=CFG)
    return frames, meta


def render_point_count_episode(seed: int, ordered: bool, N: int, size_mode: Literal["size_matched", "area_matched", "size_opposed"],
                               nohint_override: bool = False, with_candidates: bool = False) -> tuple[np.ndarray, dict]:
    """Point-and-Count: objects start settled in box; pointer counts 1..N over slots 1..5; S_N shown in slots 6..7.

    NEVER leaks S_N in slots 0..5. Pointing window start/end is jittered independently of N.
    """
    salt = 17 if ordered else 53
    for attempt in range(6):
        rng = np.random.default_rng(seed * 1009 + salt + attempt * 9973)
        scene, phys = sample_sym_scene(rng, CFG)
        if with_candidates:
            n_hop = int(rng.integers(0, 4))
            hmode: Literal["size_matched", "area_matched"] = "size_matched"
        else:
            n_hop = int(rng.integers(0, 4)) if rng.random() < 0.5 else int(rng.integers(4, 11))
            hmode = "area_matched" if n_hop >= 5 else "size_matched"
        objs, _ = sample_tray_objects(rng, scene, N, n_hop, size_mode, hopper_size_mode=hmode)
        box_ids = [o.id for o in objs if o.start_region == "box"]
        rng.shuffle(box_ids)

        # Jittered pointing window strictly independent of N
        t_a = float(rng.uniform(1.00, 1.35))
        t_b = float(rng.uniform(4.40, 4.95))

        point_sched: list[tuple[int, float, float]] = []
        sign_sched: list[tuple[float, float, int]] = []
        if nohint_override:
            # No-hint eval variant: S_0 throughout slots 0..5
            if N == 1:
                point_sched.append((-1, t_a, 5.0))
                point_sched.append((box_ids[0], 5.0, 6.0))
            else:
                step = (t_b - t_a) / (N - 1)
                for i in range(N - 1):
                    point_sched.append((box_ids[i], t_a + i * step, t_a + (i + 1) * step))
                point_sched.append((box_ids[-1], t_b, 6.0))
        else:
            if N == 1:
                point_sched.append((-1, t_a, 5.0))
                point_sched.append((box_ids[0], 5.0, 6.0))
            else:
                step = (t_b - t_a) / (N - 1)
                point_sched = [(box_ids[i], t_a + i * step, t_a + (i + 1) * step) for i in range(N - 1)]
                point_sched.append((box_ids[-1], t_b, 6.0))
                # Tubelet-aligned 1.0s signs across slots 1..5 ending cleanly on S_{N-1} in slot 5
                k_vis = min(5, N - 1)
                if ordered:
                    tail = list(range(N - k_vis, N))
                else:
                    pool = [s for s in range(1, 9) if s != N]
                    tail = [int(x) for x in rng.choice(pool, size=k_vis, replace=False)]
                slot_signs = [tail[0]] * (5 - k_vis) + tail
                for slot_i, s_val in enumerate(slot_signs):
                    sign_sched.append((float(1 + slot_i), float(2 + slot_i), s_val))

        sign_sched.append((6.0, 8.0, N))
        # Verify strict non-leak in slots 0..5
        assert all(s != N for _, te, s in sign_sched if te <= 6.0 + 1e-9), "sign leak into ctx slots"

        r = SymWorldRenderer(scene, objs, phys, cfg=CFG, sign_schedule=sign_sched, point_schedule=point_sched)
        try:
            frames, seg, nfin = r.render_clip()
        finally:
            r.close()
        if nfin != N:
            continue

        box_obj_ids = [o.id + 1 for o in objs if o.start_region == "box"]
        area_px = int(np.isin(seg[0], box_obj_ids).sum())
        sm = sign_token_mask(scene.camera)
        bm = tray_token_mask(scene.camera, scene.box)
        meta: dict = {
            "task": "count", "mode": "ordered" if ordered else "scrambled", "seed": seed,
            "N": N, "size_mode": size_mode, "box_obj_area_px": area_px,
            "point_duration_s": round(6.0 - t_a, 4), "sign_tokens": sm, "box_tokens": bm,
            "scene": scene, "objs": objs, "phys": phys,
        }
        if with_candidates:
            # Render frames_nohint on identical scene/objs/t_a/t_b + sign_candidates S_1..S_8
            ps_nh = []
            if N == 1:
                ps_nh = [(-1, t_a, 5.0), (box_ids[0], 5.0, 6.0)]
            else:
                step = (t_b - t_a) / (N - 1)
                ps_nh = [(box_ids[i], t_a + i * step, t_a + (i + 1) * step) for i in range(N - 1)] + [(box_ids[-1], t_b, 6.0)]
            r_nh = SymWorldRenderer(scene, objs, phys, cfg=CFG, sign_schedule=[(6.0, 8.0, N)], point_schedule=ps_nh)
            try:
                frames_nh, _, nfin_nh = r_nh.render_clip()
            finally:
                r_nh.close()
            if nfin_nh != N:
                continue
            cands = render_sign_candidates(scene, objs, phys, cfg=CFG)
            meta["frames_nohint"] = frames_nh
            meta["sign_candidates"] = cands
        return frames, meta
    raise RuntimeError(f"Point-and-Count failed physics after retries (seed={seed}, N={N})")


def render_given_episode(seed: int, N: int, size_mode: Literal["size_matched", "balanced_pool", "area_matched", "size_opposed"],
                         with_candidates: bool = False) -> tuple[np.ndarray, dict]:
    """Give-N: request S_N in slot 0, claw transfers N objects hopper -> box in slots 1..5, S_0 at end.

    In `area_matched`/`balanced_pool` (14 tiered objects) and `size_opposed` (12 mixed objects),
    the slot-0 hopper is fixed and N-independent, giving ZERO size/count leakage about N.
    """
    for attempt in range(8):
        rng = np.random.default_rng(seed * 1009 + 71 + attempt * 9973)
        scene, phys = sample_sym_scene(rng, CFG)
        free_box_xys = _cell_xy_grid(scene.box, rng, 9)

        big_ids: list[int] = []
        small_ids: list[int] = []
        by_tier: dict[str, list[int]] = {}
        hop_ids: list[int] = []

        if size_mode == "size_matched":
            m_hop = int(rng.integers(max(N + 1, 5), 10))
            objs, _ = sample_tray_objects(rng, scene, 0, m_hop, "size_matched", hopper_size_mode="size_matched")
            hop_ids = [o.id for o in objs if o.start_region == "hopper"]
            rng.shuffle(hop_ids)
            transfer_oids = hop_ids[:N]
        elif size_mode == "size_opposed":
            objs, big_ids, small_ids = _build_mixed_hopper(rng, scene)
            rng.shuffle(big_ids)
            rng.shuffle(small_ids)
            transfer_oids = big_ids[:N] if N <= 4 else small_ids[:N]
        elif size_mode in ("area_matched", "balanced_pool"):
            objs, by_tier = _build_area_matched_hopper(rng, scene)
            transfer_oids = _area_matched_recipe(by_tier, N)
        else:
            raise ValueError(f"unknown size_mode {size_mode!r}")

        t0 = float(rng.uniform(1.00, 1.35)) if N <= 6 else 1.00
        t1 = float(rng.uniform(4.90, 5.70)) if N <= 6 else 5.80
        dt_slot = (t1 - t0) / N
        dur = min(0.85, max(0.57, dt_slot - 0.015))
        trs = []
        for i in range(N):
            ts = t0 + i * dt_slot
            te = ts + dur
            trs.append(Transfer(src="hopper", dst="box", t_start=ts, t_end=te, drop_xy=free_box_xys[i]))

        r = SymWorldRenderer(
            scene, objs, phys, cfg=CFG, transfers=trs, sign_schedule=[(0.0, 1.35, N)], transfer_oids=transfer_oids,
        )
        try:
            frames, _, nfin = r.render_clip()
        finally:
            r.close()
        if nfin != N:
            continue

        sm = sign_token_mask(scene.camera)
        bm = tray_token_mask(scene.camera, scene.box)
        meta: dict = {
            "task": "given", "seed": seed, "N": N, "size_mode": size_mode,
            "sign_tokens": sm, "box_tokens": bm,
        }
        if with_candidates:
            # Build k=1..8 settled candidate endings using the EXACT same scene objects & hopper remainders
            obj_by_id = {o.id: o for o in objs}
            cand_list: list[list[ObjectSpec]] = []
            for k in range(1, 9):
                if size_mode == "size_opposed":
                    chosen_ids = big_ids[:k] if k <= 4 else small_ids[:k]
                elif size_mode in ("area_matched", "balanced_pool"):
                    chosen_ids = _area_matched_recipe(by_tier, k)
                else:
                    chosen_ids = hop_ids[:k]
                used = set(chosen_ids)
                c_objs = []
                for j, cid in enumerate(chosen_ids):
                    o = obj_by_id[cid]
                    x, y = free_box_xys[j]
                    z = scene.box.wall_thickness + _z_extent(o.shape, o.size) + 0.002
                    c_objs.append(o.model_copy(update={"start_region": "box", "start_pos": (x, y, z)}))
                for o in objs:
                    if o.id not in used:
                        c_objs.append(o)
                cand_list.append(c_objs)
            box_cands, cand_areas = render_box_candidates(scene, cand_list, phys, cfg=CFG, sign_id=0)
            meta["box_candidates"] = box_cands
            meta["cand_areas_px"] = cand_areas
            meta["sign_candidates"] = render_sign_candidates(scene, objs, phys, cfg=CFG)
        return frames, meta
    raise RuntimeError(f"Give-N failed physics after retries (seed={seed}, N={N})")


def _worker_train(task: tuple[int, int]) -> tuple[int, bytes, bytes | None, dict]:
    """Render one seed for training. Retries with fallback seed offsets if physics ever rejects a seed."""
    seed, idx = task
    kind = _episode_kind(idx)
    r_slot = idx % 20
    for salt in range(4):
        s_eff = seed if salt == 0 else seed + 1_000_000 * salt
        try:
            rng = np.random.default_rng(s_eff * 101 + 7)
            if kind == "list":
                fr_o, mo = render_list_episode(s_eff, ordered=True)
                fr_s, ms = render_list_episode(s_eff, ordered=False)
                return seed, _pack_frames(fr_o), _pack_frames(fr_s), {
                    "kind": "list", "ord": mo["seq"], "scr": ms["seq"],
                    "start_slot": mo["start_slot"], "scr_start_slot": ms["start_slot"],
                    "bg_box_n": mo["bg_box_n"], "bg_hop_n": mo["bg_hop_n"],
                    "scr_bg_box_n": ms["bg_box_n"], "scr_bg_hop_n": ms["bg_hop_n"],
                    "retries": salt,
                }
            if kind == "count":
                c_idx = (idx // 20) * 8 + (r_slot - 4)
                silent = (c_idx % 2 == 1)
                smode: Literal["size_matched", "area_matched"] = "size_matched" if (int(rng.integers(0, 2)) == 0) else "area_matched"
                N = ((c_idx // 2) + int(rng.integers(0, 6))) % 6 + 1
                if silent:
                    fr_nh, _ = render_point_count_episode(s_eff, ordered=True, N=N, size_mode=smode, nohint_override=True)
                    return seed, _pack_frames(fr_nh), None, {
                        "kind": "count", "N": N, "size_mode": smode, "silent": True, "retries": salt,
                    }
                fr_o, _ = render_point_count_episode(s_eff, ordered=True, N=N, size_mode=smode)
                fr_s, _ = render_point_count_episode(s_eff, ordered=False, N=N, size_mode=smode)
                return seed, _pack_frames(fr_o), _pack_frames(fr_s), {
                    "kind": "count", "N": N, "size_mode": smode, "silent": False, "retries": salt,
                }
            g_idx = (idx // 20) * 8 + (r_slot - 12)
            N = (g_idx + int(rng.integers(0, 6))) % 6 + 1
            gmode: Literal["size_matched", "area_matched"] = "size_matched" if (g_idx % 2 == 0) else "area_matched"
            fr_g, _ = render_given_episode(s_eff, N=N, size_mode=gmode)
            return seed, _pack_frames(fr_g), None, {
                "kind": "given", "N": N, "size_mode": gmode, "retries": salt,
            }
        except RuntimeError:
            continue
    raise RuntimeError(f"stage2 training seed {seed} ({kind}) failed across all fallback seeds")


def _worker_eval(task: tuple[str, int, dict]) -> tuple[str, int, dict]:
    subtask, idx, spec = task
    seed = spec["seed"]
    if subtask == "elist":
        fr, meta = render_list_episode(
            seed, ordered=True, target_end=spec["target_end"], force_tail_slots67=True, with_candidates=True,
        )
        return subtask, idx, {
            "seed": seed, "target_end": spec["target_end"], "frames": fr,
            "sign_candidates": meta["sign_candidates"], "sign_tokens": meta["sign_tokens"], "box_tokens": meta["box_tokens"],
        }
    if subtask == "ecount":
        fr, meta = render_point_count_episode(
            seed, ordered=True, N=spec["N"], size_mode=spec["size_mode"], with_candidates=True,
        )
        return subtask, idx, {
            "seed": seed, "N": spec["N"], "size_mode": spec["size_mode"],
            "frames": fr, "frames_nohint": meta["frames_nohint"], "sign_candidates": meta["sign_candidates"],
            "sign_tokens": meta["sign_tokens"], "box_tokens": meta["box_tokens"],
            "box_obj_area_px": meta["box_obj_area_px"], "point_duration_s": meta["point_duration_s"],
        }
    if subtask == "egiven":
        fr, meta = render_given_episode(seed, N=spec["N"], size_mode=spec["size_mode"], with_candidates=True)
        return subtask, idx, {
            "seed": seed, "N": spec["N"], "size_mode": spec["size_mode"],
            "frames": fr, "box_candidates": meta["box_candidates"], "sign_candidates": meta["sign_candidates"],
            "cand_areas_px": meta["cand_areas_px"], "box_tokens": meta["box_tokens"], "sign_tokens": meta["sign_tokens"],
        }
    raise ValueError(subtask)


def generate_train(out_ord: str, out_scr: str, start: int, stop: int, workers: int) -> dict:
    """Generate paired stage2_ordered_128 and stage2_scrambled_128 WebDataset shards."""
    enable_cpu_egl()
    os.makedirs(os.path.join(out_ord, "train", "possible"), exist_ok=True)
    os.makedirs(os.path.join(out_scr, "train", "possible"), exist_ok=True)
    n_total = stop - start
    check_disk(out_ord, n_total * 200_000)

    w_ord = wds.ShardWriter(os.path.join(out_ord, "train", "possible", "shard-%06d.tar"),
                            maxsize=2_000_000_000, maxcount=1000, verbose=0)
    w_scr = wds.ShardWriter(os.path.join(out_scr, "train", "possible", "shard-%06d.tar"),
                            maxsize=2_000_000_000, maxcount=1000, verbose=0)
    tasks = [(s, i) for i, s in enumerate(range(start, stop))]
    t0 = last = time.monotonic()
    counts = {"list": 0, "count": 0, "given": 0}
    ctx = mp.get_context("spawn")
    done = 0
    try:
        with ctx.Pool(workers) as pool:
            for seed, b_ord, b_scr, info in pool.imap(_worker_train, tasks, chunksize=8):
                done += 1
                counts[info["kind"]] += 1
                meta_b = json.dumps({**info, "seed": seed}).encode()
                w_ord.write({"__key__": f"stage2-ord-{seed:09d}", "clip.npz": b_ord, "meta.json": meta_b})
                w_scr.write({"__key__": f"stage2-scr-{seed:09d}",
                             "clip.npz": b_ord if b_scr is None else b_scr, "meta.json": meta_b})
                now = time.monotonic()
                if now - last > 30 or done == n_total:
                    last = now
                    print(f"[stage2-train] {done}/{n_total} ({done / (now - t0):.1f} clips/s) {counts}", flush=True)
    finally:
        w_ord.close()
        w_scr.close()
    manifest = {"seeds": [start, stop], "total": done, "counts": counts}
    for d in (out_ord, out_scr):
        with open(os.path.join(d, "manifest-stage2.json"), "w") as f:
            json.dump(manifest, f, indent=1)
    return manifest


def generate_eval(out_eval: str, eval_seed_start: int, workers: int) -> dict:
    """Generate frozen stage2_eval_128 benchmark (160 E-List, 480 E-Count, 320 E-GiveN) + visual contact sheet."""
    enable_cpu_egl()
    os.makedirs(os.path.join(out_eval, "items"), exist_ok=True)
    tasks: list[tuple[str, int, dict]] = []
    s = eval_seed_start

    # E-List: 160 items (20 per target 2..8 + 10 extra each for 7, 8)
    elist_targets = [k for k in range(2, 9) for _ in range(20)] + [7] * 10 + [8] * 10
    for i, k in enumerate(elist_targets):
        tasks.append(("elist", i, {"seed": s, "target_end": k}))
        s += 1

    # E-Count: 480 items (60 per N=1..8: 30 area_matched + 30 size_opposed)
    ecount_idx = 0
    for N in range(1, 9):
        for sm in ("area_matched", "size_opposed"):
            for _ in range(30):
                tasks.append(("ecount", ecount_idx, {"seed": s, "N": N, "size_mode": sm}))
                ecount_idx += 1
                s += 1

    # E-GiveN: 320 items (40 per N=1..8: 20 area_matched + 20 size_opposed)
    egiven_idx = 0
    for N in range(1, 9):
        for sm in ("area_matched", "size_opposed"):
            for _ in range(20):
                tasks.append(("egiven", egiven_idx, {"seed": s, "N": N, "size_mode": sm}))
                egiven_idx += 1
                s += 1

    records = {"elist": [], "ecount": [], "egiven": []}
    ctx = mp.get_context("spawn")
    t0 = time.monotonic()
    with ctx.Pool(workers) as pool:
        for sub, idx, data in pool.imap(_worker_eval, tasks, chunksize=4):
            fname = f"{sub}_{idx:04d}.npz"
            fpath = os.path.join(out_eval, "items", fname)
            meta_row = {"id": f"{sub}_{idx:04d}", "file": os.path.join("items", fname), "seed": data["seed"]}
            if sub == "elist":
                np.savez_compressed(fpath, frames=data["frames"], sign_candidates=data["sign_candidates"],
                                    sign_tokens=data["sign_tokens"], box_tokens=data["box_tokens"])
                meta_row["target_end"] = int(data["target_end"])
            elif sub == "ecount":
                np.savez_compressed(fpath, frames=data["frames"], frames_nohint=data["frames_nohint"],
                                    sign_candidates=data["sign_candidates"], sign_tokens=data["sign_tokens"],
                                    box_tokens=data["box_tokens"])
                meta_row.update({"N": int(data["N"]), "size_mode": data["size_mode"],
                                 "box_obj_area_px": int(data["box_obj_area_px"]),
                                 "point_duration_s": float(data["point_duration_s"])})
            else:
                np.savez_compressed(fpath, frames=data["frames"], box_candidates=data["box_candidates"],
                                    sign_candidates=data["sign_candidates"], box_tokens=data["box_tokens"],
                                    sign_tokens=data["sign_tokens"])
                meta_row.update({"N": int(data["N"]), "size_mode": data["size_mode"],
                                 "cand_areas_px": [int(x) for x in data["cand_areas_px"]]})
            records[sub].append(meta_row)

    for k in records:
        records[k].sort(key=lambda r: r["id"])
    summary = {"eval_seed_start": eval_seed_start, "elist": records["elist"],
               "ecount": records["ecount"], "egiven": records["egiven"]}
    with open(os.path.join(out_eval, "manifest.json"), "w") as f:
        json.dump(summary, f, indent=1)

    _save_preview_png(out_eval, records)
    print(f"[stage2-eval] generated {sum(len(v) for v in records.values())} items in {time.monotonic() - t0:.1f}s", flush=True)
    return summary


def _save_preview_png(out_eval: str, records: dict) -> None:
    """Save a crisp 2x4 contact sheet showing S_1..S_8 sign crops + sample Count & Give-N frames."""
    ec = np.load(os.path.join(out_eval, records["ecount"][len(records["ecount"]) // 2]["file"]))
    eg = np.load(os.path.join(out_eval, records["egiven"][len(records["egiven"]) // 2]["file"]))
    cands = ec["sign_candidates"]  # [8, 8, 128, 128, 3]
    sm = np.kron(ec["sign_tokens"], np.ones((8, 8), dtype=bool))
    ys, xs = np.where(sm)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1

    tiles = []
    for k in range(8):
        crop = cands[k, 0, y0:y1, x0:x1]
        tiles.append(np.asarray(Image.fromarray(crop).resize((128, 128), Image.NEAREST)))
    signs_grid = np.concatenate([np.concatenate(tiles[:4], 1), np.concatenate(tiles[4:], 1)], 0)

    # Full-frame progression strip: [Count pointing f10, Count final f28, GiveN request f1, GiveN settled f28]
    strip_frames = [
        np.asarray(Image.fromarray(ec["frames"][10]).resize((128, 128), Image.NEAREST)),
        np.asarray(Image.fromarray(ec["frames"][28]).resize((128, 128), Image.NEAREST)),
        np.asarray(Image.fromarray(eg["frames"][1]).resize((128, 128), Image.NEAREST)),
        np.asarray(Image.fromarray(eg["frames"][28]).resize((128, 128), Image.NEAREST)),
    ]
    sheet = np.concatenate([signs_grid, np.concatenate(strip_frames, 1)], 0)
    Image.fromarray(sheet).save(os.path.join(out_eval, "preview_signs_and_clips.png"))


def main():
    ap = argparse.ArgumentParser(prog="jepagen.stage2")
    ap.add_argument("--out-ord", default="/mnt/data/jepamath/stage2_ordered_128")
    ap.add_argument("--out-scr", default="/mnt/data/jepamath/stage2_scrambled_128")
    ap.add_argument("--out-eval", default="/mnt/data/jepamath/stage2_eval_128")
    ap.add_argument("--seeds", type=int, nargs=2, default=(200_000, 216_000))
    ap.add_argument("--eval-seed-start", type=int, default=300_000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--train-only", action="store_true")
    a = ap.parse_args()
    if not a.eval_only:
        generate_train(a.out_ord, a.out_scr, a.seeds[0], a.seeds[1], a.workers)
    if not a.train_only:
        generate_eval(a.out_eval, a.eval_seed_start, a.workers)


if __name__ == "__main__":
    main()
