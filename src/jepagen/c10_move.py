"""C10-Move: Moving-camera, textured-mat, cluttered tabletop benchmark & dataset generator (Workstream D).

Retires static-camera empty-box `arrival_seg` by introducing:
  1. Continuous smooth camera orbit / elevation / zoom (`CameraMotion`) across every clip.
  2. Textured checker tabletop mats + 2..4 static colorful distractor blocks outside the trays.
  3. Strictly non-empty initial scenes (`n0 in {1..3}`).
  4. Per-slot robot proprioception `motor.npy` ([S, 10]: claw pos/delta/grip + camera delta, ZERO object labels).

Pure-CPU MuJoCo rendering via `enable_cpu_egl()` (0% GPU usage).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import multiprocessing as mp
import os
import sys
import time
from typing import Literal

import numpy as np
import webdataset as wds

from .backends.base import ClipResult
from .limiter import RenderLimiter
from .run import run_episode
from .sampler import Manifest, Template, _project, _size_for, _z_extent, load_yaml, sample_episode
from .shards import check_disk
from .spec import CameraMotion, Distractor, Episode, Scene, Transfer, camera_pos_at
from .stage2 import _pack_frames
from .symworld import enable_cpu_egl
from .validate import min_visible_px, validate_clip

RES = 128
PATCH = 8
TUBELET = 4
MOTOR_DIM = 10

SHAPES = ("sphere", "box", "cylinder")
SMALL, BIG = (0.033, 0.038), (0.058, 0.062)
HB, BB, BH = ("hopper", "box"), ("box", "box"), ("box", "hopper")
R_MAP = {"BB": BB, "HB": HB, "BH": BH}
ROUTES = {"BB-BB": 0, "HB-BH": 0, "BH-HB": 0, "BB-HB": 1, "HB-BB": 1, "BH-BB": -1, "BB-BH": -1}
N0_MAP = {0: (1, 2, 3), 1: (1, 2), -1: (2, 3)}
HISTORIES = [(n0, r) for r, net in ROUTES.items() for n0 in N0_MAP[net]]  # 17 histories


def sample_camera_motion(rng: np.random.Generator) -> CameraMotion:
    """Sample smooth continuous camera motion that causes 8-18 px global background shift without occlusion leaks."""
    return CameraMotion(
        az_amp_deg=float(rng.uniform(8.0, 13.5)),
        el_amp_deg=float(rng.uniform(2.5, 5.0)),
        zoom_amp=float(rng.uniform(0.04, 0.08)),
        freq_hz=float(rng.uniform(0.14, 0.22)),
        phase_az=float(rng.uniform(0.0, 2.0 * math.pi)),
        phase_el=float(rng.uniform(0.0, 2.0 * math.pi)),
        phase_zoom=float(rng.uniform(0.0, 2.0 * math.pi)),
    )


def _tray_clearance(x: float, y: float, tray, margin: float) -> bool:
    hx = tray.inner_size[0] / 2.0 + tray.wall_thickness + margin
    hy = tray.inner_size[1] / 2.0 + tray.wall_thickness + margin
    return (abs(x - tray.center[0]) > hx) or (abs(y - tray.center[1]) > hy)


def sample_clutter_scene(scene: Scene, rng: np.random.Generator) -> Scene:
    """Upgrade a Scene with moving camera, textured checker mat, and 2..4 static tabletop distractors."""
    c1 = np.array(scene.table_color[:3], dtype=np.float64)
    # Contrasting muted second tile color (L2 >= 0.14 from c1)
    for _ in range(16):
        delta = rng.uniform(-0.22, 0.22, size=3)
        c2 = np.clip(c1 + delta, 0.12, 0.88)
        if float(np.linalg.norm(c2 - c1)) >= 0.14:
            break
    else:
        c2 = np.clip(1.0 - c1, 0.2, 0.8)
    tex_rep = (float(rng.uniform(9.0, 16.0)), float(rng.uniform(9.0, 16.0)))

    # Place 2..4 colorful static distractors on the table outside box, hopper, and screen footprints
    n_dist = int(rng.integers(2, 5))
    distractors: list[Distractor] = []
    placed_xy: list[tuple[float, float, float]] = []
    palette = [
        (0.78, 0.22, 0.22, 1.0), (0.20, 0.62, 0.28, 1.0), (0.20, 0.42, 0.80, 1.0),
        (0.82, 0.62, 0.18, 1.0), (0.68, 0.25, 0.72, 1.0), (0.18, 0.66, 0.68, 1.0),
    ]
    tw, th = scene.table_size
    x_lim = min(0.52, tw - 0.10)
    y_lim = min(0.42, th - 0.10)
    for _ in range(n_dist):
        shape = SHAPES[int(rng.integers(0, len(SHAPES)))]
        rad = float(rng.uniform(0.028, 0.052))
        size = _size_for(shape, rad)
        zh = _z_extent(shape, size)
        col = palette[int(rng.integers(0, len(palette)))]
        # Slight jitter around vivid distractor color
        col_j = tuple(float(np.clip(col[k] + rng.uniform(-0.08, 0.08), 0.08, 0.95)) for k in range(3)) + (1.0,)
        for _attempt in range(40):
            x = float(rng.uniform(-x_lim, x_lim))
            y = float(rng.uniform(-y_lim, y_lim))
            if not _tray_clearance(x, y, scene.box, rad + 0.06):
                continue
            if not _tray_clearance(x, y, scene.hopper, rad + 0.06):
                continue
            # Keep clear of the occluder screen plane
            if abs(y - scene.screen.y) < rad + 0.06 and abs(x - scene.screen.center_x) < scene.screen.width / 2.0 + rad + 0.05:
                continue
            if any(math.hypot(x - px, y - py) < rad + pr + 0.04 for px, py, pr in placed_xy):
                continue
            yaw = float(rng.uniform(0.0, 2.0 * math.pi))
            placed_xy.append((x, y, rad))
            distractors.append(Distractor(
                shape=shape, size=size, pos=(x, y, zh),
                quat=(math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)),
                color=col_j,
            ))
            break

    cam_mv = scene.camera.model_copy(update={"motion": sample_camera_motion(rng)})
    return scene.model_copy(update={
        "camera": cam_mv,
        "table_texture": "checker",
        "table_color2": (float(c2[0]), float(c2[1]), float(c2[2]), 1.0),
        "table_texrepeat": tex_rep,
        "distractors": distractors,
    })


def upgrade_episode_to_move(ep: Episode, rng: np.random.Generator, res: int = RES) -> Episode:
    """Apply C10-Move camera motion, textured mat, distractors, and target resolution to an Episode."""
    sc_mv = sample_clutter_scene(ep.scene, rng)
    return ep.model_copy(update={
        "scene": sc_mv,
        "clip": ep.clip.model_copy(update={"width": res, "height": res}),
        "meta": dict(ep.meta, c10_move=True),
    })


def extract_motor_telemetry(clip: ClipResult, tubelet: int = TUBELET) -> np.ndarray:
    """Extract [S, 10] float32 robot-internal proprioception (claw pos/delta/grip + camera delta).

    Strict zero-leak invariant: uses ONLY claw kinematics, binary gripper-closed state, and camera odometry.
    Zero object positions, zero object counts, zero object IDs.
    """
    st = clip.states
    T = len(st)
    if T % tubelet != 0:
        raise ValueError(f"clip frames {T} not divisible by tubelet {tubelet}")
    S = T // tubelet
    cam = clip.episode.scene.camera
    claw_p = np.array([s.claw_pos for s in st], dtype=np.float32)               # [T, 3]
    cam_p = np.array([camera_pos_at(cam, s.t) for s in st], dtype=np.float32)   # [T, 3]
    grip = np.array([1.0 if s.count_per_region["claw"] > 0 else 0.0 for s in st], dtype=np.float32)  # [T]

    out = np.zeros((S, MOTOR_DIM), dtype=np.float32)
    scale_pos = np.array([0.5, 0.5, 0.9], dtype=np.float32)
    for s in range(S):
        i0 = s * tubelet
        i1 = i0 + tubelet
        ip = max(0, i0 - 1)
        out[s, 0:3] = claw_p[i0:i1].mean(axis=0) / scale_pos
        out[s, 3:6] = (claw_p[i1 - 1] - claw_p[ip]) / 0.25
        out[s, 6] = float(grip[i0:i1].mean())
        out[s, 7:10] = (cam_p[i1 - 1] - cam_p[ip]) / 0.25
    return out


def box_tokens_at(ep: Episode, t: float, res: int = RES, grid: int = RES // PATCH) -> np.ndarray:
    """Bool [grid, grid] box-interior token mask at time t under moving camera."""
    from matplotlib.path import Path
    from scipy.spatial import ConvexHull

    b, c = ep.scene.box, ep.clip
    cam_t = ep.scene.camera.model_copy(update={"pos": camera_pos_at(ep.scene.camera, t), "motion": None})
    hx, hy = b.inner_size[0] / 2.0, b.inner_size[1] / 2.0
    zs = (0.0, b.wall_height + 0.14)
    pts = np.array([(b.center[0] + sx * hx, b.center[1] + sy * hy, z) for sx in (-1, 1) for sy in (-1, 1) for z in zs])
    ndc = _project(cam_t, c.width / c.height, pts)
    px = np.stack([(ndc[:, 0] + 1.0) / 2.0 * res, (1.0 - ndc[:, 1]) / 2.0 * res], 1)
    hull = Path(px[ConvexHull(px).vertices])
    s = res // grid
    yy, xx = np.mgrid[0:res, 0:res]
    inside = hull.contains_points(np.stack([xx.ravel() + 0.5, yy.ravel() + 0.5], 1)).reshape(res, res)
    frac = inside.reshape(grid, s, grid, s).mean((1, 3))
    return frac >= 0.25


def box_tokens_per_slot(ep: Episode, res: int = RES, grid: int = RES // PATCH, tubelet: int = TUBELET) -> np.ndarray:
    """Bool [S, grid, grid] projected box tokens at each slot midpoint."""
    S = ep.clip.n_frames // tubelet
    out = np.zeros((S, grid, grid), dtype=bool)
    for s in range(S):
        t_mid = (s * tubelet + (tubelet - 1) / 2.0) / ep.clip.fps
        out[s] = box_tokens_at(ep, t_mid, res=res, grid=grid)
    return out


def hopper_mask_per_frame(ep: Episode, res: int = RES, patch: int = PATCH) -> tuple[np.ndarray, np.ndarray]:
    """Bool ([T, res, res], [T, res, res]) per-frame hopper mask and 1-patch ring under moving camera."""
    from matplotlib.path import Path
    from scipy.ndimage import binary_dilation
    from scipy.spatial import ConvexHull

    h, c = ep.scene.hopper, ep.clip
    hx = h.inner_size[0] / 2.0 + h.wall_thickness
    hy = h.inner_size[1] / 2.0 + h.wall_thickness
    pts = np.array([(h.center[0] + sx * hx, h.center[1] + sy * hy, z)
                    for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, h.wall_height + 0.14)])
    yy, xx = np.mgrid[0:res, 0:res]
    grid_pts = np.stack([xx.ravel() + 0.5, yy.ravel() + 0.5], 1)
    T = c.n_frames
    masks = np.zeros((T, res, res), dtype=bool)
    rings = np.zeros((T, res, res), dtype=bool)
    for i, t in enumerate(c.frame_times()):
        cam_t = ep.scene.camera.model_copy(update={"pos": camera_pos_at(ep.scene.camera, t), "motion": None})
        ndc = _project(cam_t, c.width / c.height, pts)
        px = np.stack([(ndc[:, 0] + 1.0) / 2.0 * res, (1.0 - ndc[:, 1]) / 2.0 * res], 1)
        inside = Path(px[ConvexHull(px).vertices]).contains_points(grid_pts).reshape(res, res)
        m = binary_dilation(inside, iterations=patch)
        masks[i] = m
        rings[i] = binary_dilation(m, iterations=patch) & ~m
    return masks, rings


def mask_hopper_moving(frames: np.ndarray, hopper_px_frames: np.ndarray, hopper_ring_frames: np.ndarray, ctx: int) -> np.ndarray:
    """Replace moving hopper region in context frames [:ctx] with per-frame ring median color."""
    out = frames.copy()
    # Supports [N, T, H, W, 3] or [T, H, W, 3]
    if out.ndim == 4:
        for t in range(ctx):
            m, r = hopper_px_frames[t], hopper_ring_frames[t]
            if m.any() and r.any():
                out[t, m] = np.median(out[t, r], axis=0).astype(np.uint8)
        return out
    for t in range(ctx):
        m, r = hopper_px_frames[t], hopper_ring_frames[t]
        if m.any() and r.any():
            fill = np.median(out[:, t, r], axis=1).astype(np.uint8)  # [N, 3]
            out[:, t, m] = fill[:, None, :]
    return out


def _pack_npy(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr)
    return buf.getvalue()


_WORKER_STATE: dict = {}


def _init_worker(template_path: str):
    enable_cpu_egl()
    scripts_dir = os.path.join(os.path.dirname(__file__), "..", "..", "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    _WORKER_STATE["tpl"] = load_yaml(template_path, Template)
    _WORKER_STATE["man"] = Manifest()
    _WORKER_STATE["lim"] = RenderLimiter(f"/tmp/c10move_lim_{os.getpid()}", 10000.0)


def _worker_train(task: tuple[int, int]) -> tuple[int, bytes, bytes, bytes, dict] | None:
    seed, res = task
    from jepatrain.data import token_seg

    t = _WORKER_STATE["tpl"]
    man = _WORKER_STATE["man"]
    lim = _WORKER_STATE["lim"]
    for salt in range(12):
        s_eff = seed if salt == 0 else seed + 10_000_000 * salt
        ep = sample_episode(t, man, "train", s_eff)
        if ep.violation is not None or ep.glides:
            continue
        if int(ep.meta.get("n0", 0)) < 1:
            continue
        rng = np.random.default_rng([s_eff, 202604])
        ep_mv = upgrade_episode_to_move(ep, rng, res=res)
        try:
            clip, diag = run_episode(ep_mv, "mujoco", lim)
        except RuntimeError:
            continue
        val = validate_clip(clip, diag)
        if not val.ok:
            continue
        motor = extract_motor_telemetry(clip, tubelet=TUBELET)
        seg_tok = token_seg(clip.seg, res=res, patch=PATCH, tubelet=TUBELET)
        meta = dict(ep_mv.meta, seed=seed, eff_seed=s_eff, retries=salt, motor_dim=MOTOR_DIM)
        return seed, _pack_frames(clip.frames), _pack_npy(motor), _pack_npy(seg_tok), meta
    return None


def generate_c10_move_train(
    out_dir: str,
    template_path: str,
    start: int = 700_000,
    n_target: int = 12_000,
    workers: int = 40,
    res: int = RES,
) -> dict:
    """Generate C10-Move WebDataset shards with frames, motor.npy ([8, 10]), and oracle tokseg.npy (unused when mask_weight=0)."""
    os.makedirs(os.path.join(out_dir, "train", "possible"), exist_ok=True)
    check_disk(out_dir, n_target * 200_000)

    writer = wds.ShardWriter(
        os.path.join(out_dir, "train", "possible", "shard-%06d.tar"),
        maxsize=2_000_000_000, maxcount=1000, verbose=0,
    )
    t0 = last = time.monotonic()
    kept = 0
    tried = 0
    n0_counts: dict[str, int] = {}
    vis_counts: dict[str, int] = {}
    ctx = mp.get_context("spawn")
    seed_cur = start
    chunk = max(workers * 12, 384)
    try:
        with ctx.Pool(workers, initializer=_init_worker, initargs=(template_path,)) as pool:
            while kept < n_target:
                batch_n = min(chunk, int((n_target - kept) * 1.5) + workers * 2)
                tasks = [(seed_cur + i, res) for i in range(batch_n)]
                seed_cur += batch_n
                for res_item in pool.imap(_worker_train, tasks, chunksize=8):
                    tried += 1
                    if res_item is None or kept >= n_target:
                        continue
                    seed, b_fr, b_mot, b_seg, meta = res_item
                    assert int(meta["n0"]) >= 1
                    kept += 1
                    k_n0 = str(meta["n0"])
                    n0_counts[k_n0] = n0_counts.get(k_n0, 0) + 1
                    k_vis = str(meta.get("visibility", "unknown"))
                    vis_counts[k_vis] = vis_counts.get(k_vis, 0) + 1
                    writer.write({
                        "__key__": f"c10move-{seed:09d}",
                        "clip.npz": b_fr,
                        "motor.npy": b_mot,
                        "tokseg.npy": b_seg,
                        "meta.json": json.dumps(meta).encode(),
                    })
                    now = time.monotonic()
                    if now - last > 20 or kept == n_target:
                        last = now
                        print(f"[c10-move-train] {kept}/{n_target} (tried {tried}, {kept / (now - t0):.1f} clips/s) n0={n0_counts}", flush=True)
    finally:
        writer.close()

    manifest = {
        "start_seed": start,
        "end_seed": seed_cur,
        "total": kept,
        "tried": tried,
        "res": res,
        "motor_dim": MOTOR_DIM,
        "n0_counts": n0_counts,
        "visibility_counts": vis_counts,
    }
    with open(os.path.join(out_dir, "manifest-c10-move.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


def _worker_eval_scene(task: tuple[int, dict, int]) -> tuple[int, str, dict, dict] | None:
    """Render one pre-filtered 17-history C10-Move evaluation scene on a CPU worker."""
    seed, base_dict, res = task
    from c6_items import item_checks  # noqa: E402
    from c10_items import make_sources  # noqa: E402

    base = Episode.model_validate(base_dict)
    shape = SHAPES[seed % 3]
    try:
        h_static = make_sources(base, seed)
    except ValueError:
        return None

    # Shared moving camera + textured mat + distractors across all 17 histories of this scene
    rng_sc = np.random.default_rng([seed, 20260417])
    sc_mv = sample_clutter_scene(next(iter(h_static.values())).scene, rng_sc)
    h_mv = {
        k: ep.model_copy(update={
            "scene": sc_mv,
            "clip": ep.clip.model_copy(update={"width": res, "height": res}),
            "meta": dict(ep.meta, c10_move=True),
        })
        for k, ep in h_static.items()
    }

    lim = _WORKER_STATE["lim"]
    clips: dict[str, ClipResult] = {}
    infos = set()
    for k, ep in h_mv.items():
        try:
            clip, diag = run_episode(ep, "mujoco", lim)
        except RuntimeError:
            return None
        if not validate_clip(clip, diag).ok:
            return None
        r2, inf = item_checks({k: clip}, clip.episode.clip.fps)
        r2_clean = [x for x in r2 if "not visible in context" not in x and "grasps" not in x]
        if r2_clean:
            return None
        infos.add((inf["ctx"], inf["first_post_slot"]))
        clips[k] = clip
    if len(infos) != 1:
        return None

    ctx, first = next(iter(infos))
    names = list(h_mv)
    ep0 = h_mv[names[0]]
    hop_m, hop_r = hopper_mask_per_frame(ep0, res=res, patch=PATCH)
    box_s = box_tokens_per_slot(ep0, res=res, grid=res // PATCH, tubelet=TUBELET)
    mv_px = min_visible_px(res, res)

    # Verify transfers cleanly under moving hopper mask
    trecs = {}
    for k in names:
        cl = clips[k]
        ep = cl.episode
        st = cl.states
        times = np.array([s.t for s in st])
        tr = [a for a in ep.actions if isinstance(a, Transfer)]
        grasps = [(e["t"], e["object_id"]) for e in cl.events if e["event"] == "grasp"]
        rels = [e["t"] for e in cl.events if e["event"] == "release"]
        if len(grasps) != len(tr) or len(rels) != len(tr):
            return None
        recs_k = []
        for a, (tg, oid), trl in zip(tr, grasps, rels):
            before = [s for s in st if s.t < tg][-1]
            after = [s for s in st if s.t >= trl + 0.3]
            reg0 = next(o["region"] for o in before.objects if o["id"] == oid)
            reg1 = next(o["region"] for o in after[0].objects if o["id"] == oid) if after else None
            if (reg0, reg1) != (a.src, a.dst):
                return None
            if trl >= ctx / ep.clip.fps - 1.0 / ep.clip.fps:
                return None
            vis = [i for i in range(min(ctx, len(cl.seg))) if tg <= times[i] <= trl and int(((cl.seg[i] == oid + 1) & ~hop_m[i]).sum()) >= mv_px]
            if not vis:
                return None
            recs_k.append({
                "object": int(oid), "src": a.src, "dst": a.dst,
                "region_before": reg0, "region_after": reg1,
                "t_grasp": float(tg), "t_release": float(trl), "visible_frames": vis,
            })
        trecs[k] = recs_k

    # Verify final object counts from simulation match schedule
    from c9_score import final_objects  # noqa: E402
    rec = {
        "seed": seed, "role": "source", "names": names, "ctx": ctx, "first_post_slot": first,
        "n_frames": int(clips[names[0]].frames.shape[0]),
        "meta": {k: h_mv[k].meta for k in names},
        "transfers": trecs,
        "episodes": {k: h_mv[k].model_dump() for k in names},
    }
    for k in names:
        if len(final_objects(rec, k)) != int(h_mv[k].meta["final"]):
            return None

    arrays = {
        "frames": np.stack([clips[k].frames for k in names]),
        "motor": np.stack([extract_motor_telemetry(clips[k], tubelet=TUBELET) for k in names]),
        "box_tokens_slots": box_s,
        "hopper_px_frames": hop_m,
        "hopper_ring_frames": hop_r,
    }
    return seed, shape, rec, arrays


def generate_c10_move_eval(
    out_dir: str,
    template_path: str,
    start: int,
    stop: int,
    per_shape: int,
    workers: int = 32,
    res: int = RES,
) -> dict:
    """Generate 17-history C10-Move evaluation (or probe-fit) scenes balanced across sphere/box/cylinder."""
    if os.path.exists(out_dir) and os.listdir(out_dir):
        raise SystemExit(f"{out_dir} is not empty: refusing to overwrite")
    os.makedirs(out_dir, exist_ok=True)
    scripts_dir = os.path.join(os.path.dirname(__file__), "..", "..", "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from c6_items import base_ok  # noqa: E402

    tpl = load_yaml(template_path, Template)
    man = Manifest()
    kept = {s: 0 for s in SHAPES}
    t0 = last = time.monotonic()
    ctx = mp.get_context("spawn")
    seed_cur = start
    tried_base = 0
    with open(os.path.join(out_dir, "items.jsonl"), "w") as logf:
        with ctx.Pool(workers, initializer=_init_worker, initargs=(template_path,)) as pool:
            while any(v < per_shape for v in kept.values()) and seed_cur < stop:
                cand_tasks = []
                while len(cand_tasks) < workers * 2 and seed_cur < stop:
                    sh = SHAPES[seed_cur % 3]
                    s_cur = seed_cur
                    seed_cur += 1
                    if kept[sh] >= per_shape:
                        continue
                    base = sample_episode(tpl, man, "train", s_cur)
                    if base_ok(base):
                        cand_tasks.append((s_cur, base.model_dump(), res))
                if not cand_tasks:
                    break
                for item in pool.imap(_worker_eval_scene, cand_tasks, chunksize=1):
                    tried_base += 1
                    if item is None:
                        continue
                    seed, shape, rec, arrays = item
                    if kept[shape] >= per_shape:
                        continue
                    np.savez_compressed(os.path.join(out_dir, f"source_{seed:09d}.npz"), **arrays)
                    logf.write(json.dumps(rec, default=float) + "\n")
                    logf.flush()
                    kept[shape] += 1
                    now = time.monotonic()
                    if now - last > 15 or all(v >= per_shape for v in kept.values()):
                        last = now
                        print(f"[c10-move-eval] kept={kept} (base_tried={tried_base}, {sum(kept.values())/(now-t0):.2f} scenes/s)", flush=True)
    summary = {"out_dir": out_dir, "kept": kept, "total_scenes": sum(kept.values()), "tried_base": tried_base, "start": start, "end_seed": seed_cur}
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return summary


def audit_arrival_seg_failure(template_path: str, n_clips: int = 24, seed_start: int = 799_000) -> dict:
    """Prove classical static-camera `arrival_seg` degrades sharply on C10-Move vs static Stage-0 scenes."""
    enable_cpu_egl()
    from sklearn.metrics import adjusted_rand_score
    from jepatrain.data import arrival_seg, token_seg

    t = load_yaml(template_path, Template)
    man = Manifest()
    lim = RenderLimiter("/tmp/c10move_audit_lim", 10000.0)

    aris_move, fg_prec_move, fg_rec_move, chg_frac_move = [], [], [], []
    aris_stat, fg_prec_stat, fg_rec_stat, chg_frac_stat = [], [], [], []
    s = seed_start
    while len(aris_move) < n_clips and s < seed_start + 500:
        ep = sample_episode(t, man, "train", s)
        s += 1
        if ep.violation is not None or ep.glides or int(ep.meta.get("n0", 0)) < 1:
            continue
        ep_st = ep.model_copy(update={"clip": ep.clip.model_copy(update={"width": RES, "height": RES})})
        ep_mv = upgrade_episode_to_move(ep, np.random.default_rng([s, 999]), res=RES)
        try:
            cl_st, d_st = run_episode(ep_st, "mujoco", lim)
            cl_mv, d_mv = run_episode(ep_mv, "mujoco", lim)
        except RuntimeError:
            continue
        if not (validate_clip(cl_st, d_st).ok and validate_clip(cl_mv, d_mv).ok):
            continue

        for cl, a_list, p_list, r_list, c_list in (
            (cl_st, aris_stat, fg_prec_stat, fg_rec_stat, chg_frac_stat),
            (cl_mv, aris_move, fg_prec_move, fg_rec_move, chg_frac_move),
        ):
            gt = token_seg(cl.seg, res=RES, patch=PATCH, tubelet=TUBELET).reshape(-1)
            pr = arrival_seg(cl.frames, patch=PATCH, tubelet=TUBELET).reshape(-1)
            gt_fg = gt > 0
            pr_fg = pr > 0
            tp = int((gt_fg & pr_fg).sum())
            prec = tp / max(1, int(pr_fg.sum())) if pr_fg.any() else 0.0
            rec = tp / max(1, int(gt_fg.sum())) if gt_fg.any() else 0.0
            ari = float(adjusted_rand_score(gt[gt_fg], pr[gt_fg])) if gt_fg.sum() > 2 else 0.0
            a_list.append(ari)
            p_list.append(prec)
            r_list.append(rec)
            # Fraction of pixels changing between consecutive slots (shows change_weight also triggers everywhere!)
            fr = cl.frames.astype(np.float32)
            diff = np.abs(fr[4:] - fr[:-4]).mean(-1) > 8.0
            c_list.append(float(diff.mean()))

    return {
        "n_clips": len(aris_move),
        "static_v4b": {
            "fg_ari": float(np.mean(aris_stat)),
            "fg_prec": float(np.mean(fg_prec_stat)),
            "fg_rec": float(np.mean(fg_rec_stat)),
            "pixel_changed_frac": float(np.mean(chg_frac_stat)),
        },
        "c10_move": {
            "fg_ari": float(np.mean(aris_move)),
            "fg_prec": float(np.mean(fg_prec_move)),
            "fg_rec": float(np.mean(fg_rec_move)),
            "pixel_changed_frac": float(np.mean(chg_frac_move)),
        },
    }


def main():
    ap = argparse.ArgumentParser(prog="jepagen.c10_move")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_tr = sub.add_parser("train")
    p_tr.add_argument("--out", required=True)
    p_tr.add_argument("--template", default="configs/v4b_small.yaml")
    p_tr.add_argument("--start", type=int, default=700_000)
    p_tr.add_argument("--n", type=int, default=12_000)
    p_tr.add_argument("--workers", type=int, default=40)

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--out", required=True)
    p_ev.add_argument("--template", default="configs/v4b_small.yaml")
    p_ev.add_argument("--start", type=int, required=True)
    p_ev.add_argument("--stop", type=int, required=True)
    p_ev.add_argument("--per-shape", type=int, required=True)
    p_ev.add_argument("--workers", type=int, default=32)

    p_au = sub.add_parser("audit-arrival")
    p_au.add_argument("--template", default="configs/v4b_small.yaml")
    p_au.add_argument("--n", type=int, default=24)

    a = ap.parse_args()
    if a.cmd == "train":
        print(json.dumps(generate_c10_move_train(a.out, a.template, a.start, a.n, a.workers), indent=2))
    elif a.cmd == "eval":
        print(json.dumps(generate_c10_move_eval(a.out, a.template, a.start, a.stop, a.per_shape, a.workers), indent=2))
    elif a.cmd == "audit-arrival":
        print(json.dumps(audit_arrival_seg_failure(a.template, a.n), indent=2))


if __name__ == "__main__":
    main()
