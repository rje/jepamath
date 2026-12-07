"""Stage 2: Visual Counting Routine data generator (pointing + non-iconic hand signs + Spaepen scrambled control).

Builds 32-frame x 128x128 (8 tubelet slots of 4 frames) videos from settled 3D v4b scenes (N in 1..6 visible objects):
  - Slot 0 (frames 0..3): static 3D scene with N objects, pointer resting at top-right, neutral sign S(0) in top-left 24x24 panel.
  - Slots 1..6 (frames 4..27): N active pointing slots placed at a random sorted subset of {1..6} (so stopping time
    does not trivially equal N), visiting the N objects in a random spatial order.
      * ordered arm   : signing panel shows S(1), S(2), ..., S(N) in fixed conventional order.
      * scrambled arm : intermediate steps 1..N-1 show a random permutation of S(1)..S(6) (Spaepen 2011 homesigner
        control); step N and Slot 7 still show the true cardinal sign S(N).
  - Slot 7 (frames 28..31): pointer at rest, signing panel holds the final cardinal sign S(N).

All 6 active visual signs S(1)..S(6) are non-iconic geometric handshapes with IDENTICAL foreground pixel area (80 px
on a 24x24 dark-slate panel aligned to the top-left 3x3 patch tokens of the 16x16 ViT grid).
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import webdataset as wds

from jepagen.shards import load_sample
from .data import downsample

PANEL_SIZE = 24  # exact 3x3 patch tokens at 128px / patch 8
SIGN_BG = np.array([28, 32, 42], dtype=np.uint8)
SIGN_BORDER = np.array([95, 105, 120], dtype=np.uint8)
SIGN_FG = np.array([242, 236, 210], dtype=np.uint8)
SIGN_NEUTRAL = np.array([115, 122, 138], dtype=np.uint8)
WAND_SHAFT = np.array([235, 175, 55], dtype=np.uint8)
WAND_TIP = np.array([255, 245, 200], dtype=np.uint8)
REST_XY = (116.0, 8.0)  # (x, y) top-right corner, well away from signing panel and trays
EXACT_SIGN_PIXELS = 80


def _make_sign_masks() -> dict[int, np.ndarray]:
    """Six strictly non-iconic, area-equalized (80 px each) 24x24 binary masks S(1)..S(6), plus neutral S(0)."""
    masks: dict[int, np.ndarray] = {}

    # S(0): neutral small centered dot (distinct from active signs)
    m0 = np.zeros((24, 24), dtype=bool)
    m0[10:14, 10:14] = True
    masks[0] = m0

    # S(1): vertical bar (16 x 5 = 80 px)
    m1 = np.zeros((24, 24), dtype=bool)
    m1[4:20, 9:14] = True
    masks[1] = m1

    # S(2): horizontal bar (5 x 16 = 80 px)
    m2 = np.zeros((24, 24), dtype=bool)
    m2[9:14, 4:20] = True
    masks[2] = m2

    # S(3): L-shape (vertical 16x3=48 + horizontal 3x11=33 - overlap? Let's make exact 80 px!)
    # Vertical col 5:8, rows 4:20 -> 48 px; bottom bar rows 17:20, cols 8:18 -> 30 px; + 2 px corner accent -> 80 px
    m3 = np.zeros((24, 24), dtype=bool)
    m3[4:20, 5:8] = True        # 16*3 = 48
    m3[16:20, 8:16] = True      # 4*8 = 32 -> total 80
    masks[3] = m3

    # S(4): inverted-L / Gamma-shape (exact 180-deg rotation of L -> 80 px)
    m4 = np.rot90(m3, 2).copy()
    masks[4] = m4

    # S(5): hollow square ring (outer 12x12 = 144 minus inner 8x8 = 64 -> exact 80 px!)
    m5 = np.zeros((24, 24), dtype=bool)
    m5[6:18, 6:18] = True
    m5[8:16, 8:16] = False
    masks[5] = m5

    # S(6): X-cross (two diagonals, exact 80 px)
    m6 = np.zeros((24, 24), dtype=bool)
    for r in range(4, 20):
        for dc in (-1, 0, 1):
            c1 = r + dc
            c2 = 23 - r + dc
            if 4 <= c1 < 20:
                m6[r, c1] = True
            if 4 <= c2 < 20:
                m6[r, c2] = True
    # Trim/pad deterministically to exact 80 px if overlap differs
    ys, xs = np.nonzero(m6)
    if len(ys) > EXACT_SIGN_PIXELS:
        # Remove symmetric outermost pixels to hit exact 80
        order = np.argsort(-((ys - 11.5) ** 2 + (xs - 11.5) ** 2), kind="stable")
        for idx in order[: len(ys) - EXACT_SIGN_PIXELS]:
            m6[ys[idx], xs[idx]] = False
    elif len(ys) < EXACT_SIGN_PIXELS:
        raise RuntimeError(f"S(6) has only {len(ys)} px")
    masks[6] = m6

    for k in range(1, 7):
        if int(masks[k].sum()) != EXACT_SIGN_PIXELS:
            raise RuntimeError(f"Sign S({k}) has {int(masks[k].sum())} px, expected {EXACT_SIGN_PIXELS}")
    return masks


SIGN_MASKS = _make_sign_masks()


def render_sign_panel(sign_id: int) -> np.ndarray:
    """Return uint8 [24, 24, 3] visual sign panel for sign_id in 0..6."""
    panel = np.empty((PANEL_SIZE, PANEL_SIZE, 3), dtype=np.uint8)
    panel[:] = SIGN_BG
    panel[0, :] = SIGN_BORDER
    panel[-1, :] = SIGN_BORDER
    panel[:, 0] = SIGN_BORDER
    panel[:, -1] = SIGN_BORDER
    col = SIGN_NEUTRAL if sign_id == 0 else SIGN_FG
    panel[SIGN_MASKS[sign_id]] = col
    return panel


SIGN_PANELS = {k: render_sign_panel(k) for k in range(7)}


def stamp_sign(frame: np.ndarray, sign_id: int) -> None:
    """In-place stamp of the 24x24 signing panel in the upper-left corner (tokens r=0..2, c=0..2)."""
    frame[:PANEL_SIZE, :PANEL_SIZE] = SIGN_PANELS[sign_id]


def draw_pointer(frame: np.ndarray, tip_x: float, tip_y: float, active: bool = False) -> None:
    """Draw a crisp 3D-style pointing wand from top-right anchor (127, 0) to (tip_x, tip_y)."""
    H, W, _ = frame.shape
    x0, y0 = 124.0, 2.0
    n_steps = max(2, int(round(max(abs(tip_x - x0), abs(tip_y - y0)) * 2)))
    xs = np.linspace(x0, tip_x, n_steps)
    ys = np.linspace(y0, tip_y, n_steps)
    for x, y in zip(xs, ys):
        ix, iy = int(round(x)), int(round(y))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = iy + dy, ix + dx
                if 0 <= ny < H and 0 <= nx < W and not (ny < PANEL_SIZE and nx < PANEL_SIZE):
                    if dy * dy + dx * dx <= 1:
                        frame[ny, nx] = WAND_SHAFT
    # Highlighted tip
    tx, ty = int(round(tip_x)), int(round(tip_y))
    rad = 2 if active else 1
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            ny, nx = ty + dy, tx + dx
            if 0 <= ny < H and 0 <= nx < W and not (ny < PANEL_SIZE and nx < PANEL_SIZE):
                if dy * dy + dx * dx <= rad * rad:
                    frame[ny, nx] = WAND_TIP


def visible_objects(seg_128: np.ndarray, min_px: int = 12) -> list[tuple[int, float, float, int]]:
    """Return list of (obj_id, cx, cy, area_px) for visible objects in a 128x128 segmentation frame."""
    objs = []
    for oid in np.unique(seg_128):
        if not (1 <= oid <= 250):
            continue
        m = seg_128 == oid
        area = int(m.sum())
        if area < min_px:
            continue
        ys, xs = np.nonzero(m)
        cy, cx = float(ys.mean()), float(xs.mean())
        # Ensure object doesn't sit under the top-left 24x24 signing panel
        if cy < PANEL_SIZE + 2 and cx < PANEL_SIZE + 2:
            continue
        objs.append((int(oid), cx, cy, area))
    return objs


def render_counting_clip(
    base_frame: np.ndarray,
    objs: list[tuple[int, float, float, int]],
    rng: random.Random,
    arm: str = "ordered",
) -> tuple[np.ndarray, dict]:
    """Render a 32x128x128x3 Stage-2 counting-routine clip from a settled 3D base frame.

    arm:
      - 'ordered'   : pointing steps 1..N sign S(1), S(2), ..., S(N) in fixed conventional order.
      - 'scrambled' : Spaepen (2011) homesigner control — steps 1..N-1 show a random permutation of S(1)..S(6);
                      step N and Slot 7 still show the true cardinal sign S(N).
    Returns (frames uint8 [32, 128, 128, 3], meta dict).
    """
    if arm not in ("ordered", "scrambled"):
        raise ValueError(f"arm must be 'ordered' or 'scrambled', got {arm!r}")
    N = len(objs)
    if not (1 <= N <= 6):
        raise ValueError(f"expected 1 <= N <= 6 objects, got {N}")

    order = list(objs)
    rng.shuffle(order)  # randomized spatial visiting order
    active_slots = sorted(rng.sample(range(1, 7), N))  # randomized timing within slots 1..6

    if arm == "ordered":
        step_signs = list(range(1, N + 1))
    else:
        pool = [1, 2, 3, 4, 5, 6]
        rng.shuffle(pool)
        # Ensure intermediate signs are scrambled while final step N holds true cardinal sign S(N)
        others = [s for s in pool if s != N]
        step_signs = others[: N - 1] + [N]

    slot_to_event = {sl: (order[k], step_signs[k], k + 1) for k, sl in enumerate(active_slots)}
    frames = np.empty((32, 128, 128, 3), dtype=np.uint8)
    prev_xy = REST_XY

    for sl in range(8):
        if sl == 0:
            sign = 0
            target_xy = REST_XY
            is_point = False
        elif sl == 7:
            sign = N
            target_xy = REST_XY
            is_point = False
        elif sl in slot_to_event:
            (_oid, cx, cy, _area), sign, _k = slot_to_event[sl]
            target_xy = (cx, max(2.0, cy - 3.0))
            is_point = True
        else:
            sign = 0
            target_xy = REST_XY
            is_point = False

        for f_in in range(4):
            fr = base_frame.copy()
            # Smoothly glide pointer on frames 0-1, hold cleanly on target on frames 2-3
            alpha = 0.5 if f_in == 0 else 1.0
            cur_x = prev_xy[0] + alpha * (target_xy[0] - prev_xy[0])
            cur_y = prev_xy[1] + alpha * (target_xy[1] - prev_xy[1])
            draw_pointer(fr, cur_x, cur_y, active=is_point and f_in >= 1)
            stamp_sign(fr, sign)
            frames[sl * 4 + f_in] = fr
        prev_xy = target_xy

    meta = {
        "n": N,
        "arm": arm,
        "fg_area": sum(o[3] for o in objs),
        "active_slots": active_slots,
        "step_signs": step_signs,
        "visit_ids": [o[0] for o in order],
    }
    return frames, meta


def _scan_shard(args: tuple[str, set[str], int]) -> dict[int, list[tuple[str, np.ndarray, list]]]:
    shard_path, exclude_ids, cap_per_n = args
    by_n: dict[int, list[tuple[str, np.ndarray, list]]] = defaultdict(list)
    for s in wds.WebDataset([shard_path], shardshuffle=False, empty_check=False):
        key = s["__key__"]
        if key in exclude_ids:
            continue
        _ep, frames, seg, _st = load_sample(s)
        seg_last = seg[-1]
        if seg_last.shape[0] != 128:
            step = seg_last.shape[0] // 128
            seg_last = seg_last[::step, ::step]
        objs = visible_objects(seg_last)
        n = len(objs)
        if 1 <= n <= 6 and len(by_n[n]) < cap_per_n:
            fr128 = downsample(frames[-1:], 128)[0]
            by_n[n].append((key, fr128, objs))
            if all(len(by_n[k]) >= cap_per_n for k in range(1, 7)):
                break
    return dict(by_n)


def _write_arm_shard(args: tuple[str, str, int, list, int, int]) -> int:
    arm, out_tar, shard_offset, chunk, seed, _ = args
    with wds.TarWriter(out_tar) as w:
        for local_i, (key, fr128, objs) in enumerate(chunk):
            idx = shard_offset + local_i
            clip_rng = random.Random(seed * 1_000_003 + idx)
            clip, meta = render_counting_clip(fr128, objs, clip_rng, arm=arm)
            meta["source_key"] = key
            buf = io.BytesIO()
            np.savez_compressed(buf, frames=clip)
            w.write({
                "__key__": f"s2-{idx:06d}",
                "clip.npz": buf.getvalue(),
                "meta.json": json.dumps(meta).encode(),
            })
    return len(chunk)


def build_dataset(
    src_dir: str,
    out_root: str,
    per_count: int,
    seed: int = 0,
    max_per_shard: int = 1000,
    exclude_ids: set[str] | None = None,
    workers: int = 18,
) -> dict:
    """Build matched ordered + scrambled Stage-2 WebDataset shards balanced across N = 1..6.

    Both arms share the EXACT same 3D base scenes, visiting order, pointing timing, and final sign S(N).
    """
    shards = sorted(glob.glob(os.path.join(src_dir, "train", "possible", "*.tar")))
    if not shards:
        raise FileNotFoundError(f"no shards under {src_dir}/train/possible")
    exclude_ids = exclude_ids or set()
    by_n: dict[int, list[tuple[str, np.ndarray, list]]] = defaultdict(list)

    n_workers = max(1, min(workers, len(shards)))
    # Each shard only needs a generous share of per_count (N=6 is rare, ~150-200/shard, so cap_per_n=per_count is fine)
    cap_per_n = per_count if len(shards) <= 2 else max(250, (per_count // len(shards)) * 3)
    if n_workers == 1:
        part = _scan_shard((shards[0], exclude_ids, per_count))
        for k, v in part.items():
            by_n[k].extend(v)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for part in ex.map(_scan_shard, [(sh, exclude_ids, cap_per_n) for sh in shards]):
                for k, v in part.items():
                    if len(by_n[k]) < per_count:
                        need = per_count - len(by_n[k])
                        by_n[k].extend(v[:need])

    counts = {k: len(by_n[k]) for k in range(1, 7)}
    min_avail = min(counts.values())
    if min_avail < per_count:
        print(f"[stage2_data] warning: requested {per_count}/count, capping balanced set at {min_avail}/count ({counts})")
        per_count = min_avail

    items = []
    for k in range(1, 7):
        items.extend(by_n[k][:per_count])
    rng_shuf = random.Random(seed)
    rng_shuf.shuffle(items)

    write_tasks = []
    for arm in ("ordered", "scrambled"):
        d = os.path.join(out_root, arm, "train", "possible")
        os.makedirs(d, exist_ok=True)
        for shard_idx, offset in enumerate(range(0, len(items), max_per_shard)):
            chunk = items[offset : offset + max_per_shard]
            out_tar = os.path.join(d, f"shard-{shard_idx:06d}.tar")
            write_tasks.append((arm, out_tar, offset, chunk, seed, shard_idx))
        with open(os.path.join(out_root, arm, "manifest.json"), "w") as f:
            json.dump({"src": src_dir, "arm": arm, "per_count": per_count, "total": len(items), "seed": seed}, f, indent=1)

    with ProcessPoolExecutor(max_workers=min(workers, len(write_tasks))) as ex:
        list(ex.map(_write_arm_shard, write_tasks))

    return {"per_count": per_count, "total": len(items), "raw_counts": counts}


def main():
    ap = argparse.ArgumentParser(prog="jepatrain.stage2_data")
    ap.add_argument("--src", required=True, help="source 3D dataset (e.g. /mnt/data/jepamath/v4b or v4b_probe)")
    ap.add_argument("--out", required=True, help="output root (writes <out>/ordered and <out>/scrambled)")
    ap.add_argument("--per-count", type=int, default=2000, help="clips per count N in 1..6")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-ids", default=None, help="optional JSON list of seed_ids to exclude")
    a = ap.parse_args()
    excl = set(json.load(open(a.exclude_ids))) if a.exclude_ids else set()
    info = build_dataset(a.src, a.out, a.per_count, seed=a.seed, exclude_ids=excl)
    print(f"[stage2_data] built matched ordered + scrambled sets -> {a.out}: {info}")


if __name__ == "__main__":
    main()
