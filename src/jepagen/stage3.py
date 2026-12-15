"""Stage 3 dataset and evaluation suite generator (Written Numeral Glyphs & Untrained Transitivity).

Pure-CPU MuJoCo rendering via symworld.enable_cpu_egl() (0% GPU usage).
Disjoint seed ranges:
  - stage3_glyph_128  : seeds [350_000, 362_000) -> 12,000 clips (Font A only, ZERO objects, Sign <-> Glyph)
  - stage3_direct_128 : seeds [370_000, 382_000) -> 12,000 clips (Font A only, N in 1..6, S_0 always, Direct -> Glyph)
  - stage3_eval_128   : seeds [400_000, ...)       -> packed into stage3_eval_128.tar (+ manifest.json + preview PNG)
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
    SEG_GLYPH, SymSceneConfig, SymWorldRenderer, enable_cpu_egl,
    glyph_token_mask, make_glyph_textures, measure_glyph_ink_and_l2,
    render_box_candidates, render_glyph_candidates, render_sign_candidates,
    sample_glyph_style, sample_sym_scene, sample_tray_objects, sign_token_mask, tray_token_mask,
)
from .sampler import _z_extent  # noqa: E402
from .shards import check_disk  # noqa: E402
from .spec import ObjectSpec, Transfer  # noqa: E402
from .stage2 import (  # noqa: E402
    _area_matched_recipe, _build_area_matched_hopper, _build_mixed_hopper,
    _cell_xy_grid, _list_sequence, _pack_frames,
)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import webdataset as wds  # noqa: E402

CFG = SymSceneConfig()


def _plaque_pixel_mask(scene, phys, gm: np.ndarray) -> np.ndarray:
    px_mask = np.kron(gm, np.ones((CFG.patch, CFG.patch), dtype=bool))
    r = SymWorldRenderer(scene, [], phys, cfg=CFG, show_glyph_plaque=True)
    try:
        r.step_to(0.05)
        _, seg = r.render_frame()
    finally:
        r.close()
    return (seg == SEG_GLYPH) & px_mask


def _render_pointing_setup(
    rng: np.random.Generator, scene, N: int,
    size_mode: Literal["size_matched", "area_matched", "size_opposed"],
    with_hopper_clutter: bool = True,
):
    if with_hopper_clutter:
        n_hop = int(rng.integers(0, 4)) if rng.random() < 0.5 else int(rng.integers(4, 11))
        hmode: Literal["size_matched", "area_matched"] = "area_matched" if n_hop >= 5 else "size_matched"
    else:
        n_hop = int(rng.integers(0, 4))
        hmode = "size_matched"
    objs, _ = sample_tray_objects(rng, scene, N, n_hop, size_mode, hopper_size_mode=hmode)
    box_ids = [o.id for o in objs if o.start_region == "box"]
    rng.shuffle(box_ids)

    t_a = float(rng.uniform(1.00, 1.35))
    t_b = float(rng.uniform(4.40, 4.95))
    if N == 1:
        point_sched = [(-1, t_a, 5.0), (box_ids[0], 5.0, 6.0)]
    else:
        step = (t_b - t_a) / (N - 1)
        point_sched = [(box_ids[i], t_a + i * step, t_a + (i + 1) * step) for i in range(N - 1)]
        point_sched.append((box_ids[-1], t_b, 6.0))
    return objs, box_ids, point_sched, round(6.0 - t_a, 4)


def _render_given_setup(rng: np.random.Generator, scene, N: int,
                        size_mode: Literal["size_matched", "area_matched", "size_opposed"]):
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
    elif size_mode == "area_matched":
        objs, by_tier = _build_area_matched_hopper(rng, scene)
        transfer_oids = _area_matched_recipe(by_tier, N)
    else:
        raise ValueError(f"unknown size_mode {size_mode!r}")

    t0 = float(rng.uniform(1.00, 1.35)) if N <= 6 else 1.00
    t1 = float(rng.uniform(4.90, 5.70)) if N <= 6 else 5.80
    dt_slot = (t1 - t0) / N
    dur = min(0.85, max(0.57, dt_slot - 0.015))
    trs = [
        Transfer(src="hopper", dst="box", t_start=t0 + i * dt_slot, t_end=t0 + i * dt_slot + dur, drop_xy=free_box_xys[i])
        for i in range(N)
    ]
    return objs, trs, transfer_oids, free_box_xys, big_ids, small_ids, by_tier, hop_ids


def render_glyph_pair_episode(
    seed: int,
    k: int,
    direction: Literal["sign2glyph", "glyph2sign"],
    font_split: Literal["A", "B"] = "A",
    jitter: bool = True,
    delay: bool | None = None,
    with_candidates: bool = False,
) -> tuple[np.ndarray, dict]:
    """Render an empty-table Sign <-> Glyph episode (strictly objects == []).

    Slots 0..3 = [0.0, 4.0)s source cue, slots 4..5 = [4.0, 6.0)s either sustained (delay=False)
    or cleared to S_0/G_0 (delay=True), slots 6..7 = [6.0, 8.0)s paired target revealed.
    """
    rng = np.random.default_rng(seed * 1009 + (31 if direction == "sign2glyph" else 47))
    scene, phys = sample_sym_scene(rng, CFG, include_glyph=True)
    style = sample_glyph_style(rng, font_split=font_split, jitter=jitter)
    tex = make_glyph_textures(style)
    if delay is None:
        delay = bool(rng.integers(0, 2))
    src_end = 4.0 if delay else 8.0

    if direction == "sign2glyph":
        sign_sched = [(0.0, src_end, k)]
        glyph_sched = [(6.0, 8.0, k)]
    elif direction == "glyph2sign":
        glyph_sched = [(0.0, src_end, k)]
        sign_sched = [(6.0, 8.0, k)]
    else:
        raise ValueError(f"unknown direction {direction!r}")

    objs: list[ObjectSpec] = []
    r = SymWorldRenderer(
        scene, objs, phys, cfg=CFG,
        sign_schedule=sign_sched, show_glyph_plaque=True,
        glyph_schedule=glyph_sched, glyph_textures=tex,
    )
    try:
        frames, _, nfin = r.render_clip()
    finally:
        r.close()
    assert nfin == 0 and len(objs) == 0, "stage3 glyph pair must contain zero objects"

    sm = sign_token_mask(scene.camera)
    gm = glyph_token_mask(scene.camera)
    meta: dict = {
        "task": direction, "seed": seed, "k": k, "delay": delay,
        "n_objects": 0, "font_split": font_split, "font_file": style["font_file"],
        "sign_tokens": sm, "glyph_tokens": gm,
    }
    if with_candidates:
        px_mask = np.kron(gm, np.ones((CFG.patch, CFG.patch), dtype=bool))
        plq_mask = _plaque_pixel_mask(scene, phys, gm)
        cands_08 = render_glyph_candidates(scene, [], phys, tex, cfg=CFG, glyph_ids=tuple(range(0, 9)))[:, 0]
        ink_fracs, min_l2_tok, min_l2_plq = measure_glyph_ink_and_l2(cands_08, plq_mask, px_mask)
        meta["glyph_ink_fracs"] = ink_fracs
        meta["min_l2_tok"] = min_l2_tok
        meta["min_l2_plq"] = min_l2_plq
        if direction == "sign2glyph":
            meta["glyph_candidates"] = cands_08[1:]  # [8, H, W, 3]
        else:
            meta["sign_candidates"] = render_sign_candidates(scene, [], phys, cfg=CFG)[:, 0]  # [8, H, W, 3]
    return frames, meta


def render_direct_point_glyph_episode(
    seed: int,
    N: int,
    size_mode: Literal["size_matched", "area_matched", "size_opposed"],
    silent: bool,
    font_split: Literal["A", "B"] = "A",
) -> tuple[np.ndarray, dict]:
    """Direct Point-and-Glyph: left plaque ALWAYS S_0, blank G_0 in slots 0..5, G_N revealed in slots 6..7."""
    for attempt in range(6):
        rng = np.random.default_rng(seed * 1009 + 61 + attempt * 9973)
        scene, phys = sample_sym_scene(rng, CFG, include_glyph=True)
        style = sample_glyph_style(rng, font_split=font_split, jitter=True)
        tex = make_glyph_textures(style)
        objs, _, point_sched, _ = _render_pointing_setup(rng, scene, N, size_mode, with_hopper_clutter=True)
        r = SymWorldRenderer(
            scene, objs, phys, cfg=CFG,
            sign_schedule=[], point_schedule=[] if silent else point_sched,
            show_glyph_plaque=True, glyph_schedule=[(6.0, 8.0, N)], glyph_textures=tex,
        )
        try:
            frames, _, nfin = r.render_clip()
        finally:
            r.close()
        if nfin != N:
            continue
        return frames, {
            "task": "direct_count", "seed": seed, "N": N, "size_mode": size_mode,
            "silent": silent, "sign_always_zero": True, "font_split": font_split, "font_file": style["font_file"],
        }
    raise RuntimeError(f"Direct Point-and-Glyph failed physics (seed={seed}, N={N})")


def render_direct_given_episode(
    seed: int,
    N: int,
    size_mode: Literal["size_matched", "area_matched", "size_opposed"],
    font_split: Literal["A", "B"] = "A",
) -> tuple[np.ndarray, dict]:
    """Direct Written Give-N: left plaque ALWAYS S_0, G_N requested on right plaque in slot 0."""
    for attempt in range(8):
        rng = np.random.default_rng(seed * 1009 + 83 + attempt * 9973)
        scene, phys = sample_sym_scene(rng, CFG, include_glyph=True)
        style = sample_glyph_style(rng, font_split=font_split, jitter=True)
        tex = make_glyph_textures(style)
        objs, trs, transfer_oids, *_ = _render_given_setup(rng, scene, N, size_mode)
        r = SymWorldRenderer(
            scene, objs, phys, cfg=CFG,
            transfers=trs, sign_schedule=[], transfer_oids=transfer_oids,
            show_glyph_plaque=True, glyph_schedule=[(0.0, 1.35, N)], glyph_textures=tex,
        )
        try:
            frames, _, nfin = r.render_clip()
        finally:
            r.close()
        if nfin != N:
            continue
        return frames, {
            "task": "direct_given", "seed": seed, "N": N, "size_mode": size_mode,
            "sign_always_zero": True, "font_split": font_split, "font_file": style["font_file"],
        }
    raise RuntimeError(f"Direct Written Give-N failed physics (seed={seed}, N={N})")


def _worker_glyph_train(task: tuple[int, int]) -> tuple[int, bytes, dict]:
    seed, idx = task
    for salt in range(4):
        s_eff = seed if salt == 0 else seed + 1_000_000 * salt
        try:
            k = (idx // 2) % 8 + 1
            direction: Literal["sign2glyph", "glyph2sign"] = "sign2glyph" if (idx % 2 == 0) else "glyph2sign"
            delay = bool(((idx // 16) + seed) % 2)
            fr, meta = render_glyph_pair_episode(
                s_eff, k=k, direction=direction, font_split="A", jitter=True, delay=delay,
            )
            info = {
                "kind": meta["task"], "k": k, "delay": delay, "n_objects": 0,
                "font_split": "A", "font_file": meta["font_file"], "retries": salt,
            }
            return seed, _pack_frames(fr), info
        except RuntimeError:
            continue
    raise RuntimeError(f"stage3_glyph seed {seed} failed")


def _worker_direct_train(task: tuple[int, int]) -> tuple[int, bytes, dict]:
    seed, idx = task
    for salt in range(5):
        s_eff = seed if salt == 0 else seed + 1_000_000 * salt
        try:
            rng = np.random.default_rng(s_eff * 101 + 19)
            smode: Literal["size_matched", "area_matched"] = "size_matched" if ((idx // 2) % 2 == 0) else "area_matched"
            N = ((idx // 4) + int(rng.integers(0, 6))) % 6 + 1
            if idx % 2 == 0:
                silent = bool((idx // 8) % 2)
                fr, meta = render_direct_point_glyph_episode(s_eff, N=N, size_mode=smode, silent=silent, font_split="A")
                return seed, _pack_frames(fr), {
                    "kind": "direct_count", "N": N, "size_mode": smode, "silent": silent,
                    "sign_always_zero": True, "font_file": meta["font_file"], "retries": salt,
                }
            fr, meta = render_direct_given_episode(s_eff, N=N, size_mode=smode, font_split="A")
            return seed, _pack_frames(fr), {
                "kind": "direct_given", "N": N, "size_mode": smode,
                "sign_always_zero": True, "font_file": meta["font_file"], "retries": salt,
            }
        except RuntimeError:
            continue
    raise RuntimeError(f"stage3_direct seed {seed} failed")


def _render_written_count_eval(seed: int, N: int, size_mode: Literal["area_matched", "size_opposed"],
                               font_split: Literal["A", "B"]) -> dict:
    for attempt in range(6):
        rng = np.random.default_rng(seed * 1009 + 131 + attempt * 9973)
        scene, phys = sample_sym_scene(rng, CFG, include_glyph=True)
        style = sample_glyph_style(rng, font_split=font_split, jitter=True)
        tex = make_glyph_textures(style)
        objs, box_ids, point_sched, dur_s = _render_pointing_setup(rng, scene, N, size_mode, with_hopper_clutter=False)

        # Ordered Stage-2 sign schedule (slots 1..5 ending on S_{N-1}, slot 6..7 -> S_N)
        sign_sched: list[tuple[float, float, int]] = []
        if N > 1:
            k_vis = min(5, N - 1)
            tail = list(range(N - k_vis, N))
            slot_signs = [tail[0]] * (5 - k_vis) + tail
            sign_sched = [(float(1 + i), float(2 + i), sv) for i, sv in enumerate(slot_signs)]
        sign_sched.append((6.0, 8.0, N))
        assert all(s != N for _, te, s in sign_sched if te <= 6.0 + 1e-9)

        # 1) Routine & nohint without right plaque (Stage-2 clean)
        r_rt = SymWorldRenderer(scene, objs, phys, cfg=CFG, sign_schedule=sign_sched, point_schedule=point_sched)
        r_nh = SymWorldRenderer(scene, objs, phys, cfg=CFG, sign_schedule=[(6.0, 8.0, N)], point_schedule=point_sched)
        # 2) Direct 1-hop with right GlyphCard (G_0 in slots 0..5 -> G_N in 6..7, S_0 always)
        r_wc = SymWorldRenderer(
            scene, objs, phys, cfg=CFG, sign_schedule=[], point_schedule=point_sched,
            show_glyph_plaque=True, glyph_schedule=[(6.0, 8.0, N)], glyph_textures=tex,
        )
        r_nhwc = SymWorldRenderer(
            scene, objs, phys, cfg=CFG, sign_schedule=[], point_schedule=[],
            show_glyph_plaque=True, glyph_schedule=[(6.0, 8.0, N)], glyph_textures=tex,
        )
        try:
            fr_rt, seg_rt, n_rt = r_rt.render_clip()
            fr_nh, _, n_nh = r_nh.render_clip()
            fr_wc, _, n_wc = r_wc.render_clip()
            fr_nhwc, _, n_nhwc = r_nhwc.render_clip()
        finally:
            r_rt.close(); r_nh.close(); r_wc.close(); r_nhwc.close()
        if not (n_rt == n_nh == n_wc == n_nhwc == N):
            continue

        box_obj_ids = [o.id + 1 for o in objs if o.start_region == "box"]
        area_px = int(np.isin(seg_rt[0], box_obj_ids).sum())
        sm = sign_token_mask(scene.camera)
        gm = glyph_token_mask(scene.camera)
        bm = tray_token_mask(scene.camera, scene.box)
        return {
            "seed": seed, "N": N, "size_mode": size_mode,
            "font_split": font_split, "font_file": style["font_file"],
            "frames": fr_rt, "frames_nohint": fr_nh,
            "frames_with_card": fr_wc, "frames_nohint_with_card": fr_nhwc,
            "sign_candidates": render_sign_candidates(scene, objs, phys, cfg=CFG)[:, 0],
            "glyph_candidates": render_glyph_candidates(scene, objs, phys, tex, cfg=CFG)[:, 0],
            "glyph_ctx": render_glyph_candidates(scene, [], phys, tex, cfg=CFG)[:, 0],
            "sign_tokens": sm, "glyph_tokens": gm, "box_tokens": bm,
            "box_obj_area_px": area_px, "point_duration_s": dur_s,
        }
    raise RuntimeError(f"E_WrittenCount failed physics (seed={seed}, N={N})")


def _render_written_given_eval(seed: int, N: int, size_mode: Literal["area_matched", "size_opposed"],
                               font_split: Literal["A", "B"]) -> dict:
    for attempt in range(8):
        rng = np.random.default_rng(seed * 1009 + 173 + attempt * 9973)
        scene, phys = sample_sym_scene(rng, CFG, include_glyph=True)
        style = sample_glyph_style(rng, font_split=font_split, jitter=True)
        tex = make_glyph_textures(style)
        objs, trs, transfer_oids, free_box_xys, big_ids, small_ids, by_tier, hop_ids = _render_given_setup(
            rng, scene, N, size_mode,
        )
        r = SymWorldRenderer(
            scene, objs, phys, cfg=CFG, transfers=trs, sign_schedule=[], transfer_oids=transfer_oids,
            show_glyph_plaque=True, glyph_schedule=[(0.0, 1.35, N)], glyph_textures=tex,
        )
        try:
            frames_g, _, nfin = r.render_clip()
        finally:
            r.close()
        if nfin != N:
            continue

        obj_by_id = {o.id: o for o in objs}
        cand_list: list[list[ObjectSpec]] = []
        for k in range(1, 9):
            chosen_ids = (big_ids[:k] if k <= 4 else small_ids[:k]) if size_mode == "size_opposed" else _area_matched_recipe(by_tier, k)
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
        return {
            "seed": seed, "N": N, "size_mode": size_mode,
            "font_split": font_split, "font_file": style["font_file"],
            "frames_glyph": frames_g,
            "box_candidates": box_cands[:, 0],  # [8, H, W, 3]
            "glyph_candidates": render_glyph_candidates(scene, objs, phys, tex, cfg=CFG)[:, 0],
            "glyph_ctx": render_glyph_candidates(scene, [], phys, tex, cfg=CFG)[:, 0],
            "sign_candidates": render_sign_candidates(scene, objs, phys, cfg=CFG)[:, 0],
            "box_tokens": tray_token_mask(scene.camera, scene.box),
            "glyph_tokens": glyph_token_mask(scene.camera),
            "sign_tokens": sign_token_mask(scene.camera),
            "cand_areas_px": cand_areas,
        }
    raise RuntimeError(f"E_WrittenGiveN failed physics (seed={seed}, N={N})")


def _render_glyph_list_eval(seed: int, target_end: int, font_split: Literal["A", "B"] = "B") -> dict:
    rng = np.random.default_rng(seed * 1009 + 199)
    scene, phys = sample_sym_scene(rng, CFG, include_glyph=True)
    style = sample_glyph_style(rng, font_split=font_split, jitter=True)
    tex = make_glyph_textures(style)
    sched, _ = _list_sequence(rng, seed, ordered=True, target_end=target_end, force_tail_slots67=True)

    r_s = SymWorldRenderer(scene, [], phys, cfg=CFG, sign_schedule=sched)
    r_g = SymWorldRenderer(
        scene, [], phys, cfg=CFG, sign_schedule=[],
        show_glyph_plaque=True, glyph_schedule=sched, glyph_textures=tex,
    )
    try:
        fr_s, _, ns = r_s.render_clip()
        fr_g, _, ng = r_g.render_clip()
    finally:
        r_s.close(); r_g.close()
    assert ns == 0 and ng == 0

    g_cands = render_glyph_candidates(scene, [], phys, tex, cfg=CFG)[:, 0]
    return {
        "seed": seed, "target_end": target_end,
        "font_split": font_split, "font_file": style["font_file"],
        "frames_sign": fr_s, "frames_glyph": fr_g,
        "sign_candidates": render_sign_candidates(scene, [], phys, cfg=CFG)[:, 0],
        "glyph_candidates": g_cands, "glyph_ctx": g_cands,
        "sign_tokens": sign_token_mask(scene.camera),
        "glyph_tokens": glyph_token_mask(scene.camera),
    }


def _worker_eval(task: tuple[str, int, dict]) -> tuple[str, int, dict]:
    subtask, idx, spec = task
    seed = spec["seed"]
    if subtask in ("esign2glyph", "eglyph2sign"):
        d = "sign2glyph" if subtask == "esign2glyph" else "glyph2sign"
        fr, meta = render_glyph_pair_episode(
            seed, k=spec["k"], direction=d, font_split=spec["font_split"],
            jitter=True, delay=False, with_candidates=True,
        )
        out = {
            "seed": seed, "k": spec["k"], "font_split": spec["font_split"], "font_file": meta["font_file"],
            "frames": fr, "sign_tokens": meta["sign_tokens"], "glyph_tokens": meta["glyph_tokens"],
            "glyph_ink_fracs": meta["glyph_ink_fracs"], "min_l2_tok": meta["min_l2_tok"], "min_l2_plq": meta["min_l2_plq"],
        }
        if d == "sign2glyph":
            out["glyph_candidates"] = meta["glyph_candidates"]
        else:
            out["sign_candidates"] = meta["sign_candidates"]
        return subtask, idx, out
    if subtask == "ewrittencount":
        return subtask, idx, _render_written_count_eval(seed, spec["N"], spec["size_mode"], spec["font_split"])
    if subtask == "ewrittengiven":
        return subtask, idx, _render_written_given_eval(seed, spec["N"], spec["size_mode"], spec["font_split"])
    if subtask == "eglyphlist":
        return subtask, idx, _render_glyph_list_eval(seed, spec["target_end"], spec["font_split"])
    raise ValueError(subtask)


def _generate_pair_wds(out_dir: str, start: int, stop: int, workers: int,
                       worker_fn, key_prefix: str, manifest_name: str, label: str) -> dict:
    enable_cpu_egl()
    os.makedirs(os.path.join(out_dir, "train", "possible"), exist_ok=True)
    n_total = stop - start
    check_disk(out_dir, n_total * 160_000)

    writer = wds.ShardWriter(
        os.path.join(out_dir, "train", "possible", "shard-%06d.tar"),
        maxsize=2_000_000_000, maxcount=1000, verbose=0,
    )
    tasks = [(s, i) for i, s in enumerate(range(start, stop))]
    t0 = last = time.monotonic()
    counts: dict[str, int] = {}
    ctx = mp.get_context("spawn")
    done = 0
    try:
        with ctx.Pool(workers) as pool:
            for seed, b_fr, info in pool.imap(worker_fn, tasks, chunksize=8):
                done += 1
                counts[info["kind"]] = counts.get(info["kind"], 0) + 1
                meta_b = json.dumps({**info, "seed": seed}).encode()
                writer.write({"__key__": f"{key_prefix}-{seed:09d}", "clip.npz": b_fr, "meta.json": meta_b})
                now = time.monotonic()
                if now - last > 30 or done == n_total:
                    last = now
                    print(f"[{label}] {done}/{n_total} ({done / (now - t0):.1f} clips/s) {counts}", flush=True)
    finally:
        writer.close()
    manifest = {"seeds": [start, stop], "total": done, "counts": counts}
    with open(os.path.join(out_dir, manifest_name), "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


def generate_glyph_train(out_dir: str, start: int, stop: int, workers: int) -> dict:
    return _generate_pair_wds(
        out_dir, start, stop, workers, _worker_glyph_train, "stage3-glyph", "manifest-stage3-glyph.json", "stage3-glyph",
    )


def generate_direct_train(out_dir: str, start: int, stop: int, workers: int) -> dict:
    return _generate_pair_wds(
        out_dir, start, stop, workers, _worker_direct_train, "stage3-direct", "manifest-stage3-direct.json", "stage3-direct",
    )


def _save_stage3_preview(out_eval: str, tar_path: str, records: dict) -> None:
    """Create preview_stage3_glyphs.png: Font A 1..8 crops, Font B 1..8 crops, and 4 full 128x128 frames."""
    with tarfile.open(tar_path, "r") as tf:
        def _load_npz(rel: str):
            raw = tf.extractfile(rel).read()
            return np.load(io.BytesIO(raw))

        fa_row = next(r for r in records["esign2glyph"] if r["font_split"] == "A")
        fb_row = next(r for r in records["esign2glyph"] if r["font_split"] == "B")
        d_fa = _load_npz(fa_row["file"])
        d_fb = _load_npz(fb_row["file"])
        d_gs = _load_npz(records["eglyph2sign"][0]["file"])
        d_wc = _load_npz(records["ewrittencount"][len(records["ewrittencount"]) // 2]["file"])
        d_wg = _load_npz(records["ewrittengiven"][len(records["ewrittengiven"]) // 2]["file"])

    def _crop_row(cands, gm):
        mask = np.kron(gm, np.ones((CFG.patch, CFG.patch), dtype=bool))
        ys, xs = np.where(mask)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        tiles = [np.asarray(Image.fromarray(cands[k, y0:y1, x0:x1]).resize((64, 64), Image.NEAREST)) for k in range(8)]
        return np.concatenate(tiles, 1)

    row_a = _crop_row(d_fa["glyph_candidates"], d_fa["glyph_tokens"])
    row_b = _crop_row(d_fb["glyph_candidates"], d_fb["glyph_tokens"])
    strip = np.concatenate([
        d_fa["frames"][28],        # Sign->Glyph revealed (Font A)
        d_gs["frames"][28],        # Glyph->Sign revealed
        d_wc["frames_with_card"][28],  # WrittenCount (G_N revealed, S_0)
        d_wg["frames_glyph"][1],   # WrittenGiveN request (slot 0 G_N, S_0)
    ], 1)
    assert strip.shape[1] == row_a.shape[1] == 512
    sheet = np.concatenate([row_a, row_b, strip], 0)
    Image.fromarray(sheet).save(os.path.join(out_eval, "preview_stage3_glyphs.png"))


def _scaled_count(base: int, scale: float) -> int:
    return max(1, int(round(base * scale)))


def generate_eval(out_eval: str, eval_seed_start: int, workers: int, eval_scale: float = 1.0) -> dict:
    """Generate frozen stage3_eval_128 packed as stage3_eval_128.tar + manifest.json + preview_stage3_glyphs.png."""
    enable_cpu_egl()
    items_dir = os.path.join(out_eval, "items")
    if os.path.exists(items_dir):
        shutil.rmtree(items_dir)
    os.makedirs(items_dir, exist_ok=True)
    tasks: list[tuple[str, int, dict]] = []
    s = eval_seed_start

    n_pair = _scaled_count(20, eval_scale)
    for sub in ("esign2glyph", "eglyph2sign"):
        idx = 0
        for fs in ("A", "B"):
            for k in range(1, 9):
                for _ in range(n_pair):
                    tasks.append((sub, idx, {"seed": s, "k": k, "font_split": fs}))
                    idx += 1; s += 1

    wc_counts = [("B", _scaled_count(15, eval_scale)), ("A", _scaled_count(5, eval_scale))]
    for sub in ("ewrittencount", "ewrittengiven"):
        idx = 0
        for fs, per_mode in wc_counts:
            for N in range(1, 9):
                for sm in ("area_matched", "size_opposed"):
                    for _ in range(per_mode):
                        tasks.append((sub, idx, {"seed": s, "N": N, "size_mode": sm, "font_split": fs}))
                        idx += 1; s += 1

    n_gl = _scaled_count(20, eval_scale)
    gl_idx = 0
    for te in range(2, 9):
        for _ in range(n_gl):
            tasks.append(("eglyphlist", gl_idx, {"seed": s, "target_end": te, "font_split": "B"}))
            gl_idx += 1; s += 1

    records: dict[str, list[dict]] = {
        "esign2glyph": [], "eglyph2sign": [], "ewrittencount": [], "ewrittengiven": [], "eglyphlist": [],
    }
    ctx = mp.get_context("spawn")
    t0 = time.monotonic()
    tar_path = os.path.join(out_eval, "stage3_eval_128.tar")
    with ctx.Pool(workers) as pool, tarfile.open(tar_path, "w") as tf:
        for sub, idx, data in pool.imap(_worker_eval, tasks, chunksize=4):
            fname = f"{sub}_{idx:04d}.npz"
            rel = os.path.join("items", fname)
            meta_row: dict = {
                "id": f"{sub}_{idx:04d}", "file": rel, "seed": int(data["seed"]),
                "font_split": data["font_split"], "font_file": data["font_file"],
            }
            buf = io.BytesIO()
            if sub == "esign2glyph":
                np.savez_compressed(buf, frames=data["frames"], glyph_candidates=data["glyph_candidates"],
                                    glyph_tokens=data["glyph_tokens"], sign_tokens=data["sign_tokens"])
                meta_row.update({
                    "k": int(data["k"]),
                    "glyph_ink_fracs": [float(x) for x in data["glyph_ink_fracs"]],
                    "min_l2_tok": float(data["min_l2_tok"]), "min_l2_plq": float(data["min_l2_plq"]),
                })
            elif sub == "eglyph2sign":
                np.savez_compressed(buf, frames=data["frames"], sign_candidates=data["sign_candidates"],
                                    sign_tokens=data["sign_tokens"], glyph_tokens=data["glyph_tokens"])
                meta_row.update({
                    "k": int(data["k"]),
                    "glyph_ink_fracs": [float(x) for x in data["glyph_ink_fracs"]],
                    "min_l2_tok": float(data["min_l2_tok"]), "min_l2_plq": float(data["min_l2_plq"]),
                })
            elif sub == "ewrittencount":
                np.savez_compressed(
                    buf, frames=data["frames"], frames_nohint=data["frames_nohint"],
                    frames_with_card=data["frames_with_card"], frames_nohint_with_card=data["frames_nohint_with_card"],
                    sign_candidates=data["sign_candidates"], glyph_candidates=data["glyph_candidates"],
                    glyph_ctx=data["glyph_ctx"], sign_tokens=data["sign_tokens"],
                    glyph_tokens=data["glyph_tokens"], box_tokens=data["box_tokens"],
                )
                meta_row.update({
                    "N": int(data["N"]), "size_mode": data["size_mode"],
                    "box_obj_area_px": int(data["box_obj_area_px"]),
                    "point_duration_s": float(data["point_duration_s"]),
                })
            elif sub == "ewrittengiven":
                np.savez_compressed(
                    buf, frames_glyph=data["frames_glyph"], box_candidates=data["box_candidates"],
                    glyph_candidates=data["glyph_candidates"], glyph_ctx=data["glyph_ctx"],
                    sign_candidates=data["sign_candidates"], box_tokens=data["box_tokens"],
                    glyph_tokens=data["glyph_tokens"], sign_tokens=data["sign_tokens"],
                )
                meta_row.update({
                    "N": int(data["N"]), "size_mode": data["size_mode"],
                    "cand_areas_px": [int(x) for x in data["cand_areas_px"]],
                })
            else:
                np.savez_compressed(
                    buf, frames_sign=data["frames_sign"], frames_glyph=data["frames_glyph"],
                    sign_candidates=data["sign_candidates"], glyph_candidates=data["glyph_candidates"],
                    glyph_ctx=data["glyph_ctx"], sign_tokens=data["sign_tokens"], glyph_tokens=data["glyph_tokens"],
                )
                meta_row.update({"target_end": int(data["target_end"])})

            raw_bytes = buf.getvalue()
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(raw_bytes)
            tf.addfile(ti, io.BytesIO(raw_bytes))
            records[sub].append(meta_row)

    shutil.rmtree(items_dir, ignore_errors=True)
    for k in records:
        records[k].sort(key=lambda r: r["id"])
    summary = {"eval_seed_start": eval_seed_start, "archive": "stage3_eval_128.tar", **records}
    with open(os.path.join(out_eval, "manifest.json"), "w") as f:
        json.dump(summary, f, indent=1)

    _save_stage3_preview(out_eval, tar_path, records)
    print(f"[stage3-eval] packed {sum(len(v) for v in records.values())} items into {tar_path} in {time.monotonic() - t0:.1f}s", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser(prog="jepagen.stage3")
    ap.add_argument("--out-glyph", default="/mnt/data/jepamath/stage3_glyph_128")
    ap.add_argument("--out-direct", default="/mnt/data/jepamath/stage3_direct_128")
    ap.add_argument("--out-eval", default="/mnt/data/jepamath/stage3_eval_128")
    ap.add_argument("--glyph-seeds", type=int, nargs=2, default=(350_000, 362_000))
    ap.add_argument("--direct-seeds", type=int, nargs=2, default=(370_000, 382_000))
    ap.add_argument("--eval-seed-start", type=int, default=400_000)
    ap.add_argument("--eval-scale", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--glyph-only", action="store_true")
    ap.add_argument("--direct-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()

    run_all = not (a.glyph_only or a.direct_only or a.eval_only)
    if run_all or a.glyph_only:
        generate_glyph_train(a.out_glyph, a.glyph_seeds[0], a.glyph_seeds[1], a.workers)
    if run_all or a.direct_only:
        generate_direct_train(a.out_direct, a.direct_seeds[0], a.direct_seeds[1], a.workers)
    if run_all or a.eval_only:
        generate_eval(a.out_eval, a.eval_seed_start, a.workers, eval_scale=a.eval_scale)


if __name__ == "__main__":
    main()
