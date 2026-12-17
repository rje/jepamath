"""Stage 5 Dual-Register (S_acc, S_rem) Self-Halting Dataset & Eval Suite Generator.

Pure-CPU MuJoCo rendering via symworld.enable_cpu_egl() (0% GPU usage).
Eliminates external Python loop counter `for step_i in range(b_hat)` by pairing the
left accumulator hand-sign (S_acc) with a right remaining-steps register (S_rem) that
counts down to S_0 (rest fist) and holds stably through slot 7.

Disjoint seed ranges:
  - stage5_dualreg_128      : seeds [600_000, 606_000) -> 6,000 clips (Font A only, 1..6 only, ZERO HELD_ADD/SUB)
  - stage5_dualreg_eval_128 : seeds [620_000, ...)      -> 332 Font B eval items (packed .tar + manifest + preview)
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
    GLYPH_EQ, GLYPH_MINUS, GLYPH_PLUS, SymSceneConfig, SymWorldRenderer,
    enable_cpu_egl, glyph_token_mask, make_glyph_textures, rem_token_mask,
    render_dualreg_frame, render_glyph_candidates, render_rem_candidates,
    render_sign_candidates, sample_glyph_style, sample_sym_scene,
    sample_tray_objects, sign_token_mask,
)
from .shards import check_disk  # noqa: E402
from .stage2 import _pack_frames  # noqa: E402
from .stage4 import (  # noqa: E402
    HELD_ADD, HELD_SUB, TRAIN_ADD, TRAIN_SUB, UNSEEN_ADD_78_CORE,
    UNSEEN_SUB_78, _arith_result,
)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import webdataset as wds  # noqa: E402

CFG = SymSceneConfig()
HELD_PAIRS: dict[str, set[tuple[int, int]]] = {"+": set(HELD_ADD), "-": set(HELD_SUB)}
B_BAL_VALS = np.array([1, 2, 3, 4, 5], dtype=np.int64)
B_BAL_PROBS = np.array([0.10, 0.20, 0.25, 0.25, 0.20], dtype=np.float64)


def _sample_train_pair(rng: np.random.Generator, op: Literal["+", "-"], b_balanced: bool = False) -> tuple[int, int]:
    """Sample one zero-leak (a, b) pair from TRAIN_ADD/SUB (uniform or stratified over b in 1..5)."""
    pairs = TRAIN_ADD if op == "+" else TRAIN_SUB
    if not b_balanced:
        return pairs[int(rng.integers(0, len(pairs)))]
    b_pick = int(rng.choice(B_BAL_VALS, p=B_BAL_PROBS))
    cands = [p for p in pairs if p[1] == b_pick]
    return cands[int(rng.integers(0, len(cands)))]


def _dualreg_trajectory(op: Literal["+", "-"], a: int, b: int, n_step_slots: int) -> tuple[list[int], list[int], int]:
    """Compute (acc_steps, rem_steps, c) starting from (a, b) for `n_step_slots` total slots including initial."""
    c = a if b == 0 else _arith_result(op, a, b)
    acc, rem = a, b
    seq_acc = [acc]
    seq_rem = [rem]
    for _ in range(n_step_slots - 1):
        if rem > 0:
            acc = acc + 1 if op == "+" else acc - 1
            rem -= 1
        seq_acc.append(acc)
        seq_rem.append(rem)
    return seq_acc, seq_rem, c


def render_dualreg_train_episode(
    seed: int,
    kind: Literal["dualreg_roll", "dualreg_hold", "dualreg_init"],
    op: Literal["+", "-"],
    a: int,
    b: int,
    allow_bg_objects: bool = True,
    check_leak: bool = True,
) -> tuple[np.ndarray, dict]:
    """Render one 32-frame training episode for stage5_dualreg_128 (strictly Font A, values <= 6)."""
    if check_leak and ((op in HELD_PAIRS and (a, b) in HELD_PAIRS[op]) or max(a, b) > 6):
        raise ValueError(f"stage5 train leak check failed: {a}{op}{b}")
    c = a if b == 0 else _arith_result(op, a, b)
    if c > 6 or (op == "+" and c < 1) or (op == "-" and c < 1):
        raise ValueError(f"stage5 train answer out of 1..6: {a}{op}{b}={c}")

    rng = np.random.default_rng(seed * 1009 + (173 if op == "+" else 191))

    if kind == "dualreg_hold":
        seq_acc = [0] + [c] * 7
        seq_rem = [0] * 8
        sign_sched = [(float(i), float(i + 1), seq_acc[i]) for i in range(8)]
        rem_sched: list[tuple[float, float, int | None]] = [(float(i), float(i + 1), seq_rem[i]) for i in range(8)]
        scene, phys = sample_sym_scene(rng, CFG, include_glyph=False)
        r = SymWorldRenderer(
            scene, [], phys, cfg=CFG,
            sign_schedule=sign_sched, show_rem_sign=True, rem_sign_schedule=rem_sched,
        )
        try:
            frames, _, nfin = r.render_clip()
        finally:
            r.close()
        assert nfin == 0
        return frames, {"kind": "dualreg_hold", "op": op, "a": c, "b": 0, "c": c}

    if kind == "dualreg_init":
        scene, phys = sample_sym_scene(rng, CFG, include_glyph=True)
        style = sample_glyph_style(rng, font_split="A", jitter=True)
        tex = make_glyph_textures(style, include_ops=True)
        op_gid = GLYPH_PLUS if op == "+" else GLYPH_MINUS
        glyph_sched = [(0.0, 1.0, a), (1.0, 2.0, op_gid), (2.0, 3.0, b), (3.0, 4.0, GLYPH_EQ)]
        tail_acc, tail_rem, _ = _dualreg_trajectory(op, a, b, n_step_slots=4)
        seq_acc = [0, 0, 0, 0, *tail_acc]
        seq_rem: list[int | None] = [None, None, None, None, *tail_rem]
        sign_sched = [(float(i), float(i + 1), seq_acc[i]) for i in range(8)]
        rem_sched = [(float(i), float(i + 1), seq_rem[i]) for i in range(8)]
        r = SymWorldRenderer(
            scene, [], phys, cfg=CFG,
            sign_schedule=sign_sched,
            show_glyph_plaque=True, glyph_schedule=glyph_sched, glyph_textures=tex,
            show_rem_sign=True, rem_sign_schedule=rem_sched,
        )
        try:
            frames, _, nfin = r.render_clip()
        finally:
            r.close()
        assert nfin == 0
        return frames, {
            "kind": "dualreg_init", "op": op, "a": a, "b": b, "c": c,
            "seq_acc": seq_acc, "seq_rem": seq_rem,
            "font_split": "A", "font_file": style["font_file"],
        }

    # dualreg_roll: slot 0=(0,0), slot 1=(a,b), slots 2..7 step until (c, 0) then hold
    tail_acc, tail_rem, _ = _dualreg_trajectory(op, a, b, n_step_slots=7)
    seq_acc = [0, *tail_acc]
    seq_rem = [0, *tail_rem]
    assert seq_acc[-1] == c and seq_rem[-1] == 0
    sign_sched = [(float(i), float(i + 1), seq_acc[i]) for i in range(8)]
    rem_sched = [(float(i), float(i + 1), seq_rem[i]) for i in range(8)]

    scene, phys = sample_sym_scene(rng, CFG, include_glyph=False)
    use_bg = allow_bg_objects and (rng.random() < 0.15)
    frames = None
    if use_bg:
        for attempt in range(4):
            rng_bg = np.random.default_rng(seed * 1009 + 70000 + attempt * 9973)
            n_total_bg = int(rng_bg.integers(1, 7))
            n_box = int(rng_bg.integers(0, n_total_bg + 1))
            n_hop = n_total_bg - n_box
            smode: Literal["size_matched", "area_matched"] = "size_matched" if rng_bg.random() < 0.5 else "area_matched"
            hmode: Literal["size_matched", "area_matched"] = "area_matched" if n_hop >= 5 else "size_matched"
            objs, _ = sample_tray_objects(rng_bg, scene, n_box, n_hop, smode, hopper_size_mode=hmode)
            r = SymWorldRenderer(
                scene, objs, phys, cfg=CFG,
                sign_schedule=sign_sched, show_rem_sign=True, rem_sign_schedule=rem_sched,
            )
            try:
                fr_cand, _, nfin = r.render_clip()
            finally:
                r.close()
            if nfin == n_box:
                frames = fr_cand
                break
        if frames is None:
            raise RuntimeError(f"dualreg_roll bg physics failed (seed={seed})")
    else:
        r = SymWorldRenderer(
            scene, [], phys, cfg=CFG,
            sign_schedule=sign_sched, show_rem_sign=True, rem_sign_schedule=rem_sched,
        )
        try:
            frames, _, nfin = r.render_clip()
        finally:
            r.close()
        assert nfin == 0

    return frames, {
        "kind": "dualreg_roll", "op": op, "a": a, "b": b, "c": c,
        "seq_acc": seq_acc, "seq_rem": seq_rem, "has_bg": bool(use_bg),
    }


def _worker_train(task: tuple[int, int, bool]) -> tuple[int, bytes, dict]:
    seed, idx, b_balanced = task
    mod = idx % 10
    for salt in range(6):
        s_eff = seed if salt == 0 else seed + 1_000_000 * salt
        try:
            rng = np.random.default_rng(s_eff * 101 + 59)
            if mod == 8:
                op: Literal["+", "-"] = "+" if ((idx // 10) % 2 == 0) else "-"
                c = int(((idx // 20) % 6) + 1)
                fr, meta = render_dualreg_train_episode(s_eff, "dualreg_hold", op, c, 0, allow_bg_objects=False)
                return seed, _pack_frames(fr), {**meta, "retries": salt}
            kind: Literal["dualreg_roll", "dualreg_init"] = "dualreg_init" if mod == 9 else "dualreg_roll"
            k_sub = (idx // 10) if kind == "dualreg_init" else (idx - idx // 5)
            op = "+" if (k_sub % 2 == 0) else "-"
            a, b = _sample_train_pair(rng, op, b_balanced=bool(b_balanced and kind == "dualreg_roll"))
            fr, meta = render_dualreg_train_episode(s_eff, kind, op, a, b, allow_bg_objects=(kind == "dualreg_roll"))
            return seed, _pack_frames(fr), {**meta, "retries": salt}
        except RuntimeError:
            continue
    raise RuntimeError(f"stage5 train seed {seed} failed")


def generate_dualreg_train(
    out_dir: str,
    start: int = 600_000,
    stop: int = 606_000,
    workers: int = 48,
    b_balanced: bool = False,
) -> dict:
    """Generate stage5_dualreg_128 WebDataset shards (80% dualreg_roll, 10% dualreg_hold, 10% dualreg_init)."""
    enable_cpu_egl()
    os.makedirs(os.path.join(out_dir, "train", "possible"), exist_ok=True)
    n_total = stop - start
    check_disk(out_dir, n_total * 180_000)

    writer = wds.ShardWriter(
        os.path.join(out_dir, "train", "possible", "shard-%06d.tar"),
        maxsize=2_000_000_000, maxcount=1000, verbose=0,
    )
    tasks = [(s, i, b_balanced) for i, s in enumerate(range(start, stop))]
    t0 = last = time.monotonic()
    counts: dict[str, int] = {}
    b_counts_roll: dict[str, int] = {str(k): 0 for k in range(1, 6)}
    ctx = mp.get_context("spawn")
    done = 0
    try:
        with ctx.Pool(workers) as pool:
            for seed, b_fr, info in pool.imap(_worker_train, tasks, chunksize=8):
                # Enforce strict zero-leak assertion on every written sample
                assert info["c"] <= 6 and info["a"] <= 6 and info["b"] <= 6
                if info.get("font_split"):
                    assert info["font_split"] == "A"
                assert not (info["op"] in HELD_PAIRS and (info["a"], info["b"]) in HELD_PAIRS[info["op"]])
                done += 1
                counts[info["kind"]] = counts.get(info["kind"], 0) + 1
                if info["kind"] == "dualreg_roll":
                    b_key = str(info["b"])
                    b_counts_roll[b_key] = b_counts_roll.get(b_key, 0) + 1
                meta_b = json.dumps({**info, "seed": seed}).encode()
                writer.write({"__key__": f"stage5-dualreg-{seed:09d}", "clip.npz": b_fr, "meta.json": meta_b})
                now = time.monotonic()
                if now - last > 30 or done == n_total:
                    last = now
                    print(f"[stage5-train] {done}/{n_total} ({done / (now - t0):.1f} clips/s) {counts}", flush=True)
    finally:
        writer.close()

    manifest = {
        "seeds": [start, stop],
        "total": done,
        "counts": counts,
        "b_balanced": bool(b_balanced),
        "b_counts_roll": b_counts_roll,
    }
    with open(os.path.join(out_dir, "manifest-stage5-dualreg.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


def render_dualreg_eval_item(seed: int, op: Literal["+", "-"], a: int, b: int) -> dict:
    """Render one Font B dual-register evaluation item (b > 0 arithmetic or b == 0 already-halted)."""
    rng = np.random.default_rng(seed * 1009 + (293 if op == "+" else 307))
    c = a if b == 0 else _arith_result(op, a, b)
    scene, phys = sample_sym_scene(rng, CFG, include_glyph=True)
    style = sample_glyph_style(rng, font_split="B", jitter=True)
    tex = make_glyph_textures(style, include_ops=True)
    op_gid = GLYPH_PLUS if op == "+" else GLYPH_MINUS

    # 1. Pure Font B equation slots 0..5 (show_rem_sign=False matching Stage 3/4 G2S decoding)
    eq_sched = [(0.0, 1.0, a), (1.0, 2.0, op_gid), (2.0, 3.0, b), (3.0, 6.0, GLYPH_EQ)]
    op_probe_sched = [(0.0, 1.0, 2), (1.0, 2.0, op_gid), (2.0, 3.0, 1), (3.0, 6.0, GLYPH_EQ)]
    r_eq = SymWorldRenderer(
        scene, [], phys, cfg=CFG, sign_schedule=[], show_glyph_plaque=True,
        glyph_schedule=eq_sched, glyph_textures=tex, show_rem_sign=False,
    )
    r_op = SymWorldRenderer(
        scene, [], phys, cfg=CFG, sign_schedule=[], show_glyph_plaque=True,
        glyph_schedule=op_probe_sched, glyph_textures=tex, show_rem_sign=False,
    )
    r_s0p = SymWorldRenderer(scene, [], phys, cfg=CFG, sign_schedule=[], show_rem_sign=False)
    try:
        fr_eq, _, _ = r_eq.render_clip()
        fr_op, _, _ = r_op.render_clip()
        r_s0p.set_sign(0)
        r_s0p.d.mocap_pos[r_s0p.claw_mocap] = phys.claw_home
        import mujoco
        mujoco.mj_forward(r_s0p.m, r_s0p.d)
        s0_plain, _ = r_s0p.render_frame()
    finally:
        r_eq.close(); r_op.close(); r_s0p.close()

    sm = sign_token_mask(scene.camera)
    rm = rem_token_mask(scene.camera)
    gm = glyph_token_mask(scene.camera)
    assert int((sm & rm).sum()) == 0, "sign_tokens and rem_tokens must be disjoint"

    s0_dual = render_dualreg_frame(scene, [], phys, left_sign=0, right_sign=0, cfg=CFG)
    init_true = render_dualreg_frame(scene, [], phys, left_sign=a, right_sign=b, cfg=CFG)
    sign_cands_dual = render_sign_candidates(scene, [], phys, cfg=CFG, sign_ids=tuple(range(0, 9)),
                                             show_rem_sign=True, rem_sign_id=0)[:, 0]
    rem_cands_dual = render_rem_candidates(scene, [], phys, cfg=CFG, sign_ids=tuple(range(0, 9)),
                                           left_sign_id=0)[:, 0]
    sign_cands_plain = render_sign_candidates(scene, [], phys, cfg=CFG, sign_ids=tuple(range(1, 9)),
                                              show_rem_sign=False)[:, 0]
    glyph_cands = render_glyph_candidates(scene, [], phys, tex, cfg=CFG)[:, 0]

    return {
        "seed": seed, "op": op, "a": a, "b": b, "c": c,
        "font_split": "B", "font_file": style["font_file"],
        "eq_pure_frames": fr_eq[:24],
        "op_probe_frames": fr_op[:24],
        "s0_dual_frame": s0_dual,
        "init_true_frame": init_true,
        "s0_plain_frame": s0_plain,
        "sign_candidates_dual": sign_cands_dual,
        "rem_candidates_dual": rem_cands_dual,
        "sign_candidates_plain": sign_cands_plain,
        "glyph_candidates": glyph_cands,
        "sign_tokens": sm,
        "rem_tokens": rm,
        "glyph_tokens": gm,
    }


def _worker_eval(task: tuple[int, dict]) -> tuple[int, dict]:
    idx, spec = task
    return idx, {**render_dualreg_eval_item(spec["seed"], op=spec["op"], a=spec["a"], b=spec["b"]), "group": spec["group"]}


def _save_stage5_preview(out_eval: str, tar_path: str, records: list[dict]) -> None:
    """Create preview_stage5_dualreg.png showing 8-slot strips of 2+4=6, 6-2=4, and dualreg_init."""
    fr_add, _ = render_dualreg_train_episode(699_001, "dualreg_roll", "+", 2, 4, allow_bg_objects=False, check_leak=False)
    fr_sub, _ = render_dualreg_train_episode(699_002, "dualreg_roll", "-", 6, 2, allow_bg_objects=False, check_leak=False)
    fr_init, _ = render_dualreg_train_episode(699_003, "dualreg_init", "+", 1, 4, allow_bg_objects=False)

    # Sample 1 frame per slot (frame 2 mod 4) across slots 0..7 -> 8 * 128 = 1024 wide
    rows = []
    for fr in (fr_add, fr_sub, fr_init):
        tiles = [fr[s * 4 + 2] for s in range(8)]
        rows.append(np.concatenate(tiles, axis=1))
    with tarfile.open(tar_path, "r") as tf:
        row0 = records[0]
        raw = tf.extractfile(row0["file"]).read()
        d0 = np.load(io.BytesIO(raw))
        # Strip 4: s0_dual, init_true, sign_cand[5], rem_cand[3], eq[0], eq[4], eq[8], op[4]
        tiles4 = [
            d0["s0_dual_frame"], d0["init_true_frame"],
            d0["sign_candidates_dual"][5], d0["rem_candidates_dual"][3],
            d0["eq_pure_frames"][0], d0["eq_pure_frames"][4],
            d0["eq_pure_frames"][8], d0["op_probe_frames"][4],
        ]
        rows.append(np.concatenate(tiles4, axis=1))
    sheet = np.concatenate(rows, axis=0)
    Image.fromarray(sheet).save(os.path.join(out_eval, "preview_stage5_dualreg.png"))


def generate_dualreg_eval(out_eval: str, eval_seed_start: int = 620_000, workers: int = 48) -> dict:
    """Generate frozen 332-item Font B stage5_dualreg_eval_128 benchmark."""
    enable_cpu_egl()
    os.makedirs(out_eval, exist_ok=True)
    specs: list[dict] = []
    s = eval_seed_start
    groups = [
        ("trained_add", "+", TRAIN_ADD, 4),
        ("trained_sub", "-", TRAIN_SUB, 4),
        ("heldout_add", "+", HELD_ADD, 12),
        ("heldout_sub", "-", HELD_SUB, 12),
        ("unseen_add_78_core", "+", UNSEEN_ADD_78_CORE, 8),
        ("unseen_sub_78", "-", UNSEEN_SUB_78, 6),
    ]
    for grp, op, pairs, rep in groups:
        for _ in range(rep):
            for a, b in pairs:
                specs.append({"seed": s, "group": grp, "op": op, "a": a, "b": b})
                s += 1
    for _ in range(2):
        for op in ("+", "-"):
            for c in range(1, 9):
                specs.append({"seed": s, "group": "already_halted", "op": op, "a": c, "b": 0})
                s += 1

    tar_path = os.path.join(out_eval, "stage5_dualreg_eval_128.tar")
    t0 = time.monotonic()
    records: list[dict] = []
    ctx = mp.get_context("spawn")
    tasks = list(enumerate(specs))
    with tarfile.open(tar_path, "w") as tf, ctx.Pool(workers) as pool:
        for idx, data in pool.imap(_worker_eval, tasks, chunksize=4):
            fname = f"dualreg_{idx:04d}.npz"
            rel = os.path.join("items", fname)
            buf = io.BytesIO()
            np.savez_compressed(
                buf,
                eq_pure_frames=data["eq_pure_frames"],
                op_probe_frames=data["op_probe_frames"],
                s0_dual_frame=data["s0_dual_frame"],
                init_true_frame=data["init_true_frame"],
                s0_plain_frame=data["s0_plain_frame"],
                sign_candidates_dual=data["sign_candidates_dual"],
                rem_candidates_dual=data["rem_candidates_dual"],
                sign_candidates_plain=data["sign_candidates_plain"],
                glyph_candidates=data["glyph_candidates"],
                sign_tokens=data["sign_tokens"],
                rem_tokens=data["rem_tokens"],
                glyph_tokens=data["glyph_tokens"],
            )
            raw_bytes = buf.getvalue()
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(raw_bytes)
            tf.addfile(ti, io.BytesIO(raw_bytes))
            records.append({
                "id": f"dualreg_{idx:04d}",
                "file": rel,
                "seed": int(data["seed"]),
                "font_split": data["font_split"],
                "font_file": data["font_file"],
                "group": data["group"],
                "op": data["op"],
                "a": int(data["a"]),
                "b": int(data["b"]),
                "c": int(data["c"]),
            })

    records.sort(key=lambda r: r["id"])
    summary = {"eval_seed_start": eval_seed_start, "archive": "stage5_dualreg_eval_128.tar", "items": records}
    with open(os.path.join(out_eval, "manifest.json"), "w") as f:
        json.dump(summary, f, indent=1)
    _save_stage5_preview(out_eval, tar_path, records)
    print(f"[stage5-eval] packed {len(records)} items into {tar_path} in {time.monotonic() - t0:.1f}s", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-out", type=str, default=None)
    ap.add_argument("--eval-out", type=str, default=None)
    ap.add_argument("--train-start", type=int, default=600_000)
    ap.add_argument("--train-stop", type=int, default=606_000)
    ap.add_argument("--eval-seed-start", type=int, default=620_000)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--b-balanced", action="store_true")
    args = ap.parse_args()
    if args.train_out:
        generate_dualreg_train(
            args.train_out, start=args.train_start, stop=args.train_stop,
            workers=args.workers, b_balanced=args.b_balanced,
        )
    if args.eval_out:
        generate_dualreg_eval(args.eval_out, eval_seed_start=args.eval_seed_start, workers=args.workers)


if __name__ == "__main__":
    main()
