"""Stage 3: Written Arabic-numeral glyphs G(1)..G(6) and zero-object symbol-to-symbol flashcard generator.

Design guarantees:
  - Disjoint 24x24 panel in the top-right corner (y=0..24, x=104..128 -> exact 3x3 ViT tokens r=0..2, c=13..15),
    opposite polarity (dark ink on warm cream card) from Stage-2 hand signs S(1)..S(6) (light on dark slate, top-left).
  - Exact ink-area equalization: every active glyph G(1)..G(6) has EXACTLY 72 ink pixels and identical RGB pixel sum.
  - Zero-object flashcard clips: randomized textured neutral backgrounds with ZERO 3D objects, pairing S(k) with G(k)
    (or G(rand) in the scrambled negative control) across sign_to_glyph, glyph_to_sign, and joint layouts.
"""

from __future__ import annotations

import random

import numpy as np

from .stage2_data import PANEL_SIZE, stamp_sign

GLYPH_BG = np.array([236, 232, 220], dtype=np.uint8)
GLYPH_BORDER = np.array([118, 112, 102], dtype=np.uint8)
GLYPH_FG = np.array([32, 36, 48], dtype=np.uint8)
GLYPH_NEUTRAL = np.array([175, 170, 160], dtype=np.uint8)
EXACT_GLYPH_PIXELS = 72


def _equalize_mask(m: np.ndarray, target: int = EXACT_GLYPH_PIXELS) -> np.ndarray:
    """Deterministically trim or pad border-adjacent pixels of a 24x24 glyph mask to hit exact pixel count."""
    m = m.copy()
    cur = int(m.sum())
    if cur == target:
        return m
    if cur > target:
        ys, xs = np.nonzero(m)
        # Prefer trimming pixels furthest from center (11.5, 11.5)
        order = np.argsort(-((ys - 11.5) ** 2 + (xs - 11.5) ** 2), kind="stable")
        for idx in order[: cur - target]:
            m[ys[idx], xs[idx]] = False
        return m
    # cur < target: add pixels 4-adjacent to existing stroke inside [2..22, 2..22], closest to center first
    while int(m.sum()) < target:
        cands = []
        for r in range(2, PANEL_SIZE - 2):
            for c in range(2, PANEL_SIZE - 2):
                if m[r, c]:
                    continue
                if m[r - 1, c] or m[r + 1, c] or m[r, c - 1] or m[r, c + 1]:
                    dist = (r - 11.5) ** 2 + (c - 11.5) ** 2
                    cands.append((dist, r, c))
        cands.sort()
        need = target - int(m.sum())
        for _, r, c in cands[:need]:
            m[r, c] = True
    return m


def _make_glyph_masks() -> dict[int, np.ndarray]:
    """Six distinct Arabic-numeral-style written glyphs G(1)..G(6) with exact 72 ink px each, plus neutral G(0)."""
    masks: dict[int, np.ndarray] = {}

    # G(0): neutral tiny centered dot
    m0 = np.zeros((24, 24), dtype=bool)
    m0[11:13, 11:13] = True
    masks[0] = m0

    # G(1): numeral "1" — vertical stem + top-left serif + bottom base
    m1 = np.zeros((24, 24), dtype=bool)
    m1[4:20, 10:14] = True      # 16*4 = 64
    m1[5:7, 8:10] = True        # serif +4 = 68
    m1[18:20, 8:10] = True      # base left +4 = 72
    m1[18:20, 14:16] = True     # base right +4 = 76 -> equalized to 72
    masks[1] = _equalize_mask(m1)

    # G(2): numeral "2" — top bar, upper-right, middle, lower-left, bottom bar
    m2 = np.zeros((24, 24), dtype=bool)
    m2[4:6, 6:18] = True        # top
    m2[6:11, 16:18] = True      # upper-right
    m2[11:13, 6:18] = True      # middle
    m2[13:18, 6:8] = True       # lower-left
    m2[18:20, 6:18] = True      # bottom
    masks[2] = _equalize_mask(m2)

    # G(3): numeral "3" — top, middle, bottom, full right spine
    m3 = np.zeros((24, 24), dtype=bool)
    m3[4:6, 6:18] = True        # top
    m3[11:13, 8:18] = True      # middle
    m3[18:20, 6:18] = True      # bottom
    m3[4:20, 16:18] = True      # right spine
    masks[3] = _equalize_mask(m3)

    # G(4): numeral "4" — upper-left, middle bar, full right spine
    m4 = np.zeros((24, 24), dtype=bool)
    m4[4:13, 6:8] = True        # upper-left
    m4[11:13, 6:18] = True      # middle
    m4[4:20, 14:17] = True      # right spine
    masks[4] = _equalize_mask(m4)

    # G(5): numeral "5" — top, upper-left, middle, lower-right, bottom
    m5 = np.zeros((24, 24), dtype=bool)
    m5[4:6, 6:18] = True        # top
    m5[6:11, 6:8] = True        # upper-left
    m5[11:13, 6:18] = True      # middle
    m5[13:18, 16:18] = True     # lower-right
    m5[18:20, 6:18] = True      # bottom
    masks[5] = _equalize_mask(m5)

    # G(6): numeral "6" — top, full left spine, middle, lower-right, bottom
    m6 = np.zeros((24, 24), dtype=bool)
    m6[4:6, 6:17] = True        # top
    m6[4:20, 6:8] = True        # left spine
    m6[11:13, 6:18] = True      # middle
    m6[13:18, 16:18] = True     # lower-right
    m6[18:20, 6:18] = True      # bottom
    masks[6] = _equalize_mask(m6)

    for k in range(1, 7):
        if int(masks[k].sum()) != EXACT_GLYPH_PIXELS:
            raise RuntimeError(f"Glyph G({k}) has {int(masks[k].sum())} px != {EXACT_GLYPH_PIXELS}")
    return masks


GLYPH_MASKS = _make_glyph_masks()


def render_glyph_panel(glyph_id: int) -> np.ndarray:
    """Return uint8 [24, 24, 3] written glyph card for glyph_id in 0..6."""
    panel = np.empty((PANEL_SIZE, PANEL_SIZE, 3), dtype=np.uint8)
    panel[:] = GLYPH_BG
    panel[0, :] = GLYPH_BORDER
    panel[-1, :] = GLYPH_BORDER
    panel[:, 0] = GLYPH_BORDER
    panel[:, -1] = GLYPH_BORDER
    col = GLYPH_NEUTRAL if glyph_id == 0 else GLYPH_FG
    panel[GLYPH_MASKS[glyph_id]] = col
    return panel


GLYPH_PANELS = {k: render_glyph_panel(k) for k in range(7)}


def stamp_glyph(frame: np.ndarray, glyph_id: int) -> None:
    """In-place stamp of the 24x24 written glyph card in the upper-right corner (tokens r=0..2, c=13..15)."""
    frame[:PANEL_SIZE, -PANEL_SIZE:] = GLYPH_PANELS[glyph_id]


def render_flashcard_clip(
    sign_id: int,
    glyph_id: int,
    rng: random.Random,
    layout: str | None = None,
) -> np.ndarray:
    """Render a 32x128x128x3 ZERO-OBJECT symbol-to-symbol flashcard clip pairing S(sign_id) and G(glyph_id).

    Background is a randomized smooth textured slate (zero 3D objects, zero trays, zero pointers).
    Layouts:
      - 'sign_to_glyph' : Slots 0..3 show (S(k), G(0)); Slots 4..7 show (S(k), G(k))
      - 'glyph_to_sign' : Slots 0..3 show (S(0), G(k)); Slots 4..7 show (S(k), G(k))
      - 'joint'         : Slots 0..7 show (S(k), G(k))
    """
    if layout is None:
        layout = rng.choice(("sign_to_glyph", "glyph_to_sign", "joint"))

    # Randomized smooth neutral background (no objects!)
    np_rng = np.random.default_rng(rng.randrange(1 << 30))
    base_rgb = np_rng.integers(55, 165, size=(1, 1, 3), dtype=np.int16)
    grad_y = np.linspace(-18, 18, 128, dtype=np.float32)[:, None, None] * np_rng.uniform(-1.0, 1.0)
    grad_x = np.linspace(-18, 18, 128, dtype=np.float32)[None, :, None] * np_rng.uniform(-1.0, 1.0)
    noise = np_rng.integers(-6, 7, size=(128, 128, 3), dtype=np.int16)
    bg = np.clip(base_rgb + grad_y.astype(np.int16) + grad_x.astype(np.int16) + noise, 20, 220).astype(np.uint8)

    fr_a = bg.copy()
    fr_b = bg.copy()
    if layout == "sign_to_glyph":
        stamp_sign(fr_a, sign_id)
        stamp_glyph(fr_a, 0)
        stamp_sign(fr_b, sign_id)
        stamp_glyph(fr_b, glyph_id)
    elif layout == "glyph_to_sign":
        stamp_sign(fr_a, 0)
        stamp_glyph(fr_a, glyph_id)
        stamp_sign(fr_b, sign_id)
        stamp_glyph(fr_b, glyph_id)
    elif layout == "joint":
        stamp_sign(fr_a, sign_id)
        stamp_glyph(fr_a, glyph_id)
        fr_b = fr_a
    else:
        raise ValueError(f"unknown layout: {layout!r}")

    frames = np.empty((32, 128, 128, 3), dtype=np.uint8)
    frames[:16] = fr_a[None]
    frames[16:] = fr_b[None]
    return frames
