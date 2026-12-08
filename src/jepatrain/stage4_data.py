"""Stage 4: Grounded Symbolic Arithmetic data generator (addition & subtraction with held-out equations).

Top symbolic strip (y=0..24, token rows r=0..2):
  - x=0..24   (c=0..2)  : Operand 1 glyph G(a)
  - x=32..56  (c=4..6)  : Operator ('+' or '-'), both area-equalized to EXACT_GLYPH_PIXELS (72 px)
  - x=64..88  (c=8..10) : Operand 2 glyph G(b)
  - x=104..128(c=13..15): Answer glyph G(ans) (neutral G(0) in Slots 0..5, revealed G(ans) in Slots 6..7)

Bottom 3D visual stream (y=24..128):
  - Grounded clips: real settled 3D v4b frames (from stage2_train_ordered / stage2_eval_ordered):
      * Addition a + b = c: Slots 0..1 = scene(a), Slots 2..3 = scene(b), Slots 4..7 = scene(c)
      * Subtraction c - a = b: Slots 0..1 = scene(c), Slots 2..3 = scene(a), Slots 4..7 = scene(b)
  - Pure symbolic clips: randomized smooth textured slate (ZERO 3D objects).
"""

from __future__ import annotations

import glob
import io
import json
import os
import random
import tarfile
from collections import defaultdict

import numpy as np

from .stage2_data import PANEL_SIZE
from .stage3_data import (
    EXACT_GLYPH_PIXELS,
    GLYPH_BG,
    GLYPH_BORDER,
    GLYPH_FG,
    GLYPH_PANELS,
    _equalize_mask,
)

# All 15 valid addition equations (a + b = c in 1..6) and 15 subtraction equations (c - a = b in 1..6)
ALL_ADD: list[tuple[int, str, int, int]] = [
    (a, "+", b, a + b) for a in range(1, 6) for b in range(1, 7 - a)
]
ALL_SUB: list[tuple[int, str, int, int]] = [
    (c, "-", a, c - a) for c in range(2, 7) for a in range(1, c)
]

# Pre-registered 8 held-out equations (NEVER seen during training):
# 2 commutativity pairs + 2 novel symmetric pairs, and their 4 exact subtraction inverses
HELD_OUT_ADD: list[tuple[int, str, int, int]] = [
    (2, "+", 3, 5),
    (4, "+", 2, 6),
    (2, "+", 2, 4),
    (3, "+", 3, 6),
]
HELD_OUT_SUB: list[tuple[int, str, int, int]] = [
    (5, "-", 2, 3),
    (6, "-", 4, 2),
    (4, "-", 2, 2),
    (6, "-", 3, 3),
]
HELD_OUT_EQS: list[tuple[int, str, int, int]] = HELD_OUT_ADD + HELD_OUT_SUB

_HELD_SET = set(HELD_OUT_EQS)
TRAIN_ADD: list[tuple[int, str, int, int]] = [e for e in ALL_ADD if e not in _HELD_SET]
TRAIN_SUB: list[tuple[int, str, int, int]] = [e for e in ALL_SUB if e not in _HELD_SET]
TRAIN_EQS: list[tuple[int, str, int, int]] = TRAIN_ADD + TRAIN_SUB


def _make_op_masks() -> dict[str, np.ndarray]:
    """Area-equalized (72 ink px each) 24x24 operator masks for '+' and '-'."""
    # '+' cross: horizontal 4x16 + vertical 16x4 - 4x4 overlap = 112 -> equalized to 72
    mp = np.zeros((PANEL_SIZE, PANEL_SIZE), dtype=bool)
    mp[10:14, 4:20] = True
    mp[4:20, 10:14] = True
    mp = _equalize_mask(mp, EXACT_GLYPH_PIXELS)

    # '-' horizontal bar: 4x18 = 72 px exact!
    mm = np.zeros((PANEL_SIZE, PANEL_SIZE), dtype=bool)
    mm[10:14, 3:21] = True
    mm = _equalize_mask(mm, EXACT_GLYPH_PIXELS)

    for k, m in (("+", mp), ("-", mm)):
        if int(m.sum()) != EXACT_GLYPH_PIXELS:
            raise RuntimeError(f"Operator {k!r} has {int(m.sum())} px != {EXACT_GLYPH_PIXELS}")
    return {"+": mp, "-": mm}


OP_MASKS = _make_op_masks()


def _render_op_panel(op: str) -> np.ndarray:
    panel = np.empty((PANEL_SIZE, PANEL_SIZE, 3), dtype=np.uint8)
    panel[:] = GLYPH_BG
    panel[0, :] = GLYPH_BORDER
    panel[-1, :] = GLYPH_BORDER
    panel[:, 0] = GLYPH_BORDER
    panel[:, -1] = GLYPH_BORDER
    panel[OP_MASKS[op]] = GLYPH_FG
    return panel


OP_PANELS = {op: _render_op_panel(op) for op in ("+", "-")}


def stamp_equation(frame: np.ndarray, a: int, op: str, b: int, ans: int) -> None:
    """Stamp the 4 disjoint 24x24 symbolic panels across the top strip (y=0..24)."""
    frame[:PANEL_SIZE, 0:24] = GLYPH_PANELS[a]
    frame[:PANEL_SIZE, 32:56] = OP_PANELS[op]
    frame[:PANEL_SIZE, 64:88] = GLYPH_PANELS[b]
    frame[:PANEL_SIZE, 104:128] = GLYPH_PANELS[ans]


def make_neutral_bg(rng: random.Random) -> np.ndarray:
    """Return a uint8 [128, 128, 3] randomized smooth neutral slate background (zero 3D objects)."""
    np_rng = np.random.default_rng(rng.randrange(1 << 30))
    base_rgb = np_rng.integers(55, 165, size=(1, 1, 3), dtype=np.int16)
    grad_y = np.linspace(-18, 18, 128, dtype=np.float32)[:, None, None] * np_rng.uniform(-1.0, 1.0)
    grad_x = np.linspace(-18, 18, 128, dtype=np.float32)[None, :, None] * np_rng.uniform(-1.0, 1.0)
    noise = np_rng.integers(-6, 7, size=(128, 128, 3), dtype=np.int16)
    return np.clip(base_rgb + grad_y.astype(np.int16) + grad_x.astype(np.int16) + noise, 20, 220).astype(np.uint8)


def load_scene_bank(stage2_dir: str, max_per_n: int | None = None) -> dict[int, list[tuple[np.ndarray, int]]]:
    """Load settled 128x128x3 base frames and fg_area indexed by object count N in 1..6 from Stage-2 tar shards."""
    shards = sorted(glob.glob(os.path.join(stage2_dir, "train", "possible", "*.tar")))
    if not shards:
        raise FileNotFoundError(f"no shards under {stage2_dir}/train/possible")
    bank: dict[int, list[tuple[np.ndarray, int]]] = defaultdict(list)
    for sh in shards:
        with tarfile.open(sh, "r") as tf:
            pending_clip: dict[str, np.ndarray] = {}
            pending_meta: dict[str, dict] = {}
            for member in tf:
                if member.name.endswith(".clip.npz"):
                    key = member.name[: -len(".clip.npz")]
                    f = tf.extractfile(member)
                    if f is not None:
                        with np.load(io.BytesIO(f.read())) as z:
                            pending_clip[key] = z["frames"][0].copy()
                elif member.name.endswith(".meta.json"):
                    key = member.name[: -len(".meta.json")]
                    f = tf.extractfile(member)
                    if f is not None:
                        pending_meta[key] = json.loads(f.read().decode())
                else:
                    continue
                if key in pending_clip and key in pending_meta:
                    fr = pending_clip.pop(key)
                    meta = pending_meta.pop(key)
                    n = int(meta["n"])
                    if max_per_n is None or len(bank[n]) < max_per_n:
                        bank[n].append((fr, int(meta["fg_area"])))
        if max_per_n is not None and all(len(bank[k]) >= max_per_n for k in range(1, 7)):
            break
    return dict(bank)


def render_arithmetic_clip(
    eq: tuple[int, str, int, int],
    rng: random.Random,
    scene_bank: dict[int, list[tuple[np.ndarray, int]]] | None = None,
    drop_operands: bool = False,
) -> tuple[np.ndarray, dict]:
    """Render a 32x128x128x3 Stage-4 arithmetic clip for equation (a, op, b, ans).

    If scene_bank is provided (grounded 3D mode):
      - Slots 0..1 (frames 0..7)  : settled 3D scene with `a` objects + top strip `G(a) op G(b) G(0)`
      - Slots 2..3 (frames 8..15) : settled 3D scene with `b` objects + top strip `G(a) op G(b) G(0)`
      - Slots 4..5 (frames 16..23): settled 3D scene with `ans` objects + top strip `G(a) op G(b) G(0)`
      - Slots 6..7 (frames 24..31): settled 3D scene with `ans` objects + top strip `G(a) op G(b) G(ans)`
    If scene_bank is None (pure symbolic mode):
      - All 32 frames share a randomized neutral slate background (ZERO 3D objects), with `G(0)` in Slots 0..5
        and `G(ans)` in Slots 6..7.
    """
    a, op, b, ans = eq
    if scene_bank is not None:
        fr_a, area_a = rng.choice(scene_bank[a])
        fr_b, area_b = rng.choice(scene_bank[b])
        fr_ans, area_ans = rng.choice(scene_bank[ans])
    else:
        bg = make_neutral_bg(rng)
        fr_a = fr_b = fr_ans = bg
        area_a = area_b = area_ans = 0

    sa = 0 if drop_operands else a
    sb = 0 if drop_operands else b
    f01 = fr_a.copy()
    stamp_equation(f01, sa, op, sb, 0)
    f23 = fr_b.copy()
    stamp_equation(f23, sa, op, sb, 0)
    f45 = fr_ans.copy()
    stamp_equation(f45, sa, op, sb, 0)
    f67 = fr_ans.copy()
    stamp_equation(f67, sa, op, sb, ans)

    frames = np.empty((32, 128, 128, 3), dtype=np.uint8)
    frames[0:8] = f01[None]
    frames[8:16] = f23[None]
    frames[16:24] = f45[None]
    frames[24:32] = f67[None]

    meta = {
        "a": a,
        "op": op,
        "b": b,
        "ans": ans,
        "grounded": scene_bank is not None,
        "fg_area": area_ans,
        "area_a": area_a,
        "area_b": area_b,
    }
    return frames, meta
