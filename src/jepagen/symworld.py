"""Pure-CPU 3D symbolic tabletop simulator built on MuJoCo (Stage 2–4 environments).

Provides:
  - enable_cpu_egl(): configures Mesa software EGL with CUDA_VISIBLE_DEVICES="".
  - HandSignMechanic (SIGN_CODES): constant-weight (8, 4) 3D hand signs S_1..S_8 with equal pixel area,
    high pairwise discriminability (Hamming distance >= 4), and neutral fist S_0.
  - SymWorldRenderer: renders 32-frame 128x128 episodes combining v4b tabletop objects, 3D claw
    pointing/transferring (via shared ClawController rules), and live SignHand changes, plus fast
    static candidate rendering (sign_candidates, box_candidates) and exact token projection masks.
"""

from __future__ import annotations

import colorsys
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from .backends.base import (
    CLAW_PAD_HALF, CLAW_ROD_RADIUS, ClawController, RESERVE_Z,
    choose_drop, classify_region, lerp3, pick_topmost, smoothstep, z_extent,
)
from .sampler import _project, _size_for, _volume, _z_extent
from .spec import Camera, Clip, Episode, Light, ObjectSpec, Physics, Scene, Screen, Transfer, Tray


def enable_cpu_egl() -> None:
    """Force pure-CPU Mesa software EGL before initializing MuJoCo rendering."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    os.environ.setdefault("MUJOCO_GL", "egl")
    mesa_icd = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
    if os.path.exists(mesa_icd):
        os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = mesa_icd


enable_cpu_egl()

import mujoco  # noqa: E402

# Segmentation labels for symworld (uint8 per pixel)
SEG_BG = 0
SEG_SIGN = 251
SEG_BOX_FLOOR = 252
SEG_REM_SIGN = 253
SEG_CLAW = 254
SEG_GLYPH = 255  # outside 1..250 so token_seg never treats the glyph plaque as an object ID

# Fixed 3D glyph plaque layout in the upper-right quadrant (exact X-mirror of SIGN_CENTER).
GLYPH_CENTER = (0.24, 0.27, 0.38)
GLYPH_PLAQUE_HALF = (0.122, 0.122, 0.008)
GLYPH_TEX_SIZE = 64
GLYPH_TARGET_INK = 0.24
GLYPH_BG_RGBA = (0.94, 0.94, 0.96, 1.0)
GLYPH_INK_RGB = (0.04, 0.05, 0.08)
GLYPH_PLUS = 9
GLYPH_MINUS = 10
GLYPH_EQ = 11
GLYPH_CHAR_MAP: dict[int, str] = {
    **{k: str(k) for k in range(1, 9)},
    GLYPH_PLUS: "+",
    GLYPH_MINUS: "-",  # ASCII '-' only; cmss10/cmtt10/cmr10 render '\u2212' as tofu
    GLYPH_EQ: "=",
}

from .glyph_fonts import FONT_A_FILES, FONT_B_FILES

# Permuted Paley (11, 5, 2) BIBD difference set {0, 2, 3, 4, 8} mod 11:
# Balanced shifts (3, 6, 1, 0, 8, 9, 5, 7) have distinct consecutive deltas [3, 6, 10, 8, 1, 7, 2].
# Every sign has weight 5, and EVERY one of the 28 pairs (S_i, S_j) has EXACT Hamming distance 6 (overlap 2).
SIGN_NUM_RAYS = 11
SIGN_NUM_FINGERS = 5
SIGN_CODES: dict[int, tuple[int, ...]] = {
    0: (),
    1: (0, 3, 5, 6, 7),
    2: (3, 6, 8, 9, 10),
    3: (1, 3, 4, 5, 9),
    4: (0, 2, 3, 4, 8),
    5: (0, 1, 5, 8, 10),
    6: (0, 1, 2, 6, 9),
    7: (2, 5, 7, 8, 9),
    8: (0, 4, 7, 9, 10),
}

# Fixed 3D plaque layout in the upper-left quadrant (leaving upper-right [+0.24, +0.26, 0.34] free for Stage 3/4 glyphs).
SIGN_CENTER = (-0.24, 0.27, 0.38)
SIGN_PLAQUE_HALF = (0.122, 0.122, 0.008)
SIGN_TILT_RAD = math.radians(36.0)
SIGN_PALM_RADIUS = 0.022
SIGN_FINGER_RADIUS = 0.0095
SIGN_FINGER_HALF_LEN = 0.031
SIGN_FINGER_ORBIT = 0.063
SIGN_PALM_RGBA = (0.28, 0.22, 0.18, 1.0)
SIGN_FINGER_RGBA = (0.10, 0.12, 0.18, 1.0)
SIGN_PLAQUE_RGBA = (0.90, 0.90, 0.92, 1.0)

CLAW_HOME_SYM = (0.0, -0.09, 0.20)
TRAVEL_Z_SYM = 0.19
CLAW_ROD_LEN_SYM = 0.08


def _plaque_basis(tilt_rad: float = SIGN_TILT_RAD) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Right-handed orthonormal plaque basis (u=right, v=up, n=toward camera)."""
    u = np.array([1.0, 0.0, 0.0], dtype=float)
    n = np.array([0.0, -math.cos(tilt_rad), math.sin(tilt_rad)], dtype=float)
    v = np.cross(n, u)
    v /= np.linalg.norm(v)
    return u, v, n


def _quat_from_z_to(direction: np.ndarray) -> tuple[float, float, float, float]:
    """Unit quaternion (w, x, y, z) rotating local +Z onto unit 3D vector `direction`."""
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    dot = float(d[2])
    if dot < -0.999999:
        return (0.0, 1.0, 0.0, 0.0)
    w = 1.0 + dot
    x, y, z = -float(d[1]), float(d[0]), 0.0
    nrm = math.sqrt(w * w + x * x + y * y + z * z)
    return (w / nrm, x / nrm, y / nrm, z / nrm)


def _quat_from_basis(u: np.ndarray, v: np.ndarray, n: np.ndarray) -> tuple[float, float, float, float]:
    """Unit quaternion (w, x, y, z) from 3x3 rotation matrix columns [u, v, n]."""
    R = np.column_stack([u, v, n])
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        return (0.25 * s, float(R[2, 1] - R[1, 2]) / s, float(R[0, 2] - R[2, 0]) / s, float(R[1, 0] - R[0, 1]) / s)
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        return (float(R[2, 1] - R[1, 2]) / s, 0.25 * s, float(R[0, 1] + R[1, 0]) / s, float(R[0, 2] + R[2, 0]) / s)
    if R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        return (float(R[0, 2] - R[2, 0]) / s, float(R[0, 1] + R[1, 0]) / s, 0.25 * s, float(R[1, 2] + R[2, 1]) / s)
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
    return (float(R[1, 0] - R[0, 1]) / s, float(R[0, 2] + R[2, 0]) / s, float(R[1, 2] + R[2, 1]) / s, 0.25 * s)


def sign_finger_poses(
    sign_id: int,
    center: tuple[float, float, float] = SIGN_CENTER,
) -> list[tuple[tuple[float, float, float], tuple[float, float, float, float]]]:
    """World (pos, quat) for the 5 SignHand fingers in sign `sign_id` (0=rest fist, 1..8=non-iconic Paley)."""
    if sign_id not in SIGN_CODES:
        raise ValueError(f"unknown sign_id {sign_id!r}, expected 0..8")
    c = np.asarray(center, dtype=float)
    u, v, n = _plaque_basis()
    base = c + n * (SIGN_PLAQUE_HALF[2] + SIGN_FINGER_RADIUS + 0.004)
    rays = SIGN_CODES[sign_id]
    if not rays:
        # Neutral closed fist: 5 compact forward-pointing knuckles clustered tightly around the palm
        q = _quat_from_z_to(n)
        offsets = ((-0.016, 0.014), (0.016, 0.014), (-0.016, -0.014), (0.016, -0.014), (0.0, 0.0))
        out = []
        for dx, dy in offsets:
            p = base + u * dx + v * dy + n * 0.004
            out.append(((float(p[0]), float(p[1]), float(p[2])), q))
        return out
    out = []
    for r in rays:
        ang = r * (2.0 * math.pi / SIGN_NUM_RAYS)
        d = math.cos(ang) * u + math.sin(ang) * v
        p = base + SIGN_FINGER_ORBIT * d
        q = _quat_from_z_to(d)
        out.append(((float(p[0]), float(p[1]), float(p[2])), q))
    return out


def _resolve_font_path(font_file: str) -> str:
    p = Path(font_file)
    if p.is_file():
        return str(p)
    ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    cand = ttf_dir / font_file
    if not cand.is_file():
        raise FileNotFoundError(f"font file {font_file!r} not found in {ttf_dir}")
    return str(cand)


def render_glyph_texture(
    digit: int,
    font_file: str = FONT_A_FILES[0],
    size: int = GLYPH_TEX_SIZE,
    target_ink: float = GLYPH_TARGET_INK,
    rot_deg: float = 0.0,
    scale: float = 1.0,
    shift_xy: tuple[float, float] = (0.0, 0.0),
    ink_rgb: tuple[float, float, float] = GLYPH_INK_RGB,
    bg_rgb: tuple[float, float, float] = GLYPH_BG_RGBA[:3],
) -> np.ndarray:
    """Render an equal-ink uint8 [size, size, 3] RGB card texture for 0 (blank) or 1..11 (digits & ops) via SDF."""
    if not 0 <= digit <= 11:
        raise ValueError(f"digit must be in 0..11, got {digit}")
    bg_u8 = np.clip(np.asarray(bg_rgb, dtype=np.float32) * 255.0, 0.0, 255.0)
    if digit == 0:
        return np.broadcast_to(bg_u8.round().astype(np.uint8)[None, None], (size, size, 3)).copy()

    glyph_str = GLYPH_CHAR_MAP[digit]
    fpath = _resolve_font_path(font_file)
    ov = size * 4
    img = Image.new("L", (ov, ov), 0)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(fpath, max(16, int(round(ov * 0.75))))
    draw.text((ov // 2, ov // 2), glyph_str, fill=255, font=font, anchor="mm")
    bbox = img.getbbox()
    if bbox is None:
        raise RuntimeError(f"empty glyph raster for digit={digit} font={font_file}")
    crop = img.crop(bbox)
    cw, ch = crop.size
    target_dim = max(8, int(round(size * 0.82 * scale)))
    ratio = target_dim / max(cw, ch)
    nw = max(4, int(round(cw * ratio)))
    nh = max(4, int(round(ch * ratio)))
    scaled = crop.resize((nw, nh), Image.Resampling.BILINEAR)
    if abs(rot_deg) > 1e-4:
        scaled = scaled.rotate(-rot_deg, resample=Image.Resampling.BILINEAR, expand=True)

    canvas = Image.new("L", (size, size), 0)
    ox = int(round((size - scaled.size[0]) / 2.0 + shift_xy[0]))
    oy = int(round((size - scaled.size[1]) / 2.0 + shift_xy[1]))
    canvas.paste(scaled, (ox, oy))
    fg = np.asarray(canvas, dtype=np.float32) > 127.0
    if not np.any(fg):
        fg = np.asarray(canvas, dtype=np.float32) > 0.0

    # Exact 28-step bisection on SDF threshold tau so continuous ink fraction alpha.mean() == target_ink.
    sdf = ndimage.distance_transform_edt(~fg) - ndimage.distance_transform_edt(fg)
    aa = 0.75
    lo, hi = float(sdf.min()) - 2.0, float(sdf.max()) + 2.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if float(np.clip(0.5 - (sdf - mid) / aa, 0.0, 1.0).mean()) < target_ink:
            lo = mid
        else:
            hi = mid
    tau = 0.5 * (lo + hi)
    alpha = np.clip(0.5 - (sdf - tau) / aa, 0.0, 1.0).astype(np.float32)[..., None]
    ink_f = np.asarray(ink_rgb, dtype=np.float32).reshape(1, 1, 3)
    bg_f = np.asarray(bg_rgb, dtype=np.float32).reshape(1, 1, 3)
    rgb = np.clip((ink_f * alpha + bg_f * (1.0 - alpha)) * 255.0, 0.0, 255.0)
    return rgb.round().astype(np.uint8)


def sample_glyph_style(rng: np.random.Generator, font_split: Literal["A", "B"] = "A",
                       jitter: bool = True) -> dict:
    """Sample a glyph font and subtle typographic/affine perturbation from disjoint split A or B."""
    pool = FONT_A_FILES if font_split == "A" else FONT_B_FILES
    font_file = str(pool[int(rng.integers(0, len(pool)))])
    if not jitter:
        return {
            "font_split": font_split,
            "font_file": font_file,
            "rot_deg": 0.0,
            "scale": 1.0,
            "shift_xy": (0.0, 0.0),
            "ink_rgb": GLYPH_INK_RGB,
        }
    v_ink = float(rng.uniform(0.03, 0.12))
    ink_rgb = tuple(float(np.clip(v_ink + rng.uniform(-0.015, 0.02), 0.02, 0.16)) for _ in range(3))
    return {
        "font_split": font_split,
        "font_file": font_file,
        "rot_deg": float(rng.uniform(-6.0, 6.0)),
        "scale": float(rng.uniform(0.90, 1.08)),
        "shift_xy": (float(rng.uniform(-3.0, 3.0)), float(rng.uniform(-3.0, 3.0))),
        "ink_rgb": ink_rgb,
    }


def make_glyph_textures(style: dict, size: int = GLYPH_TEX_SIZE,
                        target_ink: float = GLYPH_TARGET_INK,
                        include_ops: bool = False) -> dict[int, np.ndarray]:
    """Build 0..8 (or 0..11 with +, -, =) textures sharing one glyph style so all symbols match stroke/font."""
    n_syms = 12 if include_ops else 9
    return {
        k: render_glyph_texture(
            digit=k,
            font_file=style["font_file"],
            size=size,
            target_ink=target_ink,
            rot_deg=style.get("rot_deg", 0.0),
            scale=style.get("scale", 1.0),
            shift_xy=tuple(style.get("shift_xy", (0.0, 0.0))),
            ink_rgb=tuple(style.get("ink_rgb", GLYPH_INK_RGB)),
        )
        for k in range(n_syms)
    }


def _plaque_token_mask(cam: Camera, center: tuple[float, float, float],
                       plaque_half: tuple[float, float, float],
                       width: int = 128, height: int = 128, patch: int = 8) -> np.ndarray:
    from matplotlib.path import Path
    from scipy.spatial import ConvexHull

    grid = width // patch
    c = np.asarray(center, dtype=float)
    u, v, n = _plaque_basis()
    hx, hy, hz = plaque_half
    pts = np.array([
        c + sx * (hx + 0.01) * u + sy * (hy + 0.01) * v + sz * (hz + 0.02) * n
        for sx in (-1, 1) for sy in (-1, 1) for sz in (0, 1)
    ])
    ndc = _project(cam, width / height, pts)
    px = np.stack([(ndc[:, 0] + 1) / 2 * width, (1 - ndc[:, 1]) / 2 * height], 1)
    hull = Path(px[ConvexHull(px).vertices])
    yy, xx = np.mgrid[0:height, 0:width]
    inside = hull.contains_points(np.stack([xx.ravel() + 0.5, yy.ravel() + 0.5], 1)).reshape(height, width)
    return inside.reshape(grid, patch, grid, patch).mean((1, 3)) >= 0.125


def sign_token_mask(cam: Camera, width: int = 128, height: int = 128, patch: int = 8) -> np.ndarray:
    """Bool [grid, grid] token mask covering the entire HandSignMechanic plaque face."""
    return _plaque_token_mask(cam, SIGN_CENTER, SIGN_PLAQUE_HALF, width=width, height=height, patch=patch)


def glyph_token_mask(cam: Camera, width: int = 128, height: int = 128, patch: int = 8) -> np.ndarray:
    """Bool [grid, grid] token mask covering the entire right-quadrant GlyphCard plaque face."""
    return _plaque_token_mask(cam, GLYPH_CENTER, GLYPH_PLAQUE_HALF, width=width, height=height, patch=patch)


def rem_token_mask(cam: Camera, width: int = 128, height: int = 128, patch: int = 8) -> np.ndarray:
    """Bool [grid, grid] token mask covering the entire right-quadrant remainder SignHand plaque face."""
    return _plaque_token_mask(cam, GLYPH_CENTER, GLYPH_PLAQUE_HALF, width=width, height=height, patch=patch)


def tray_token_mask(cam: Camera, tray: Tray, pile_h: float = 0.10, width: int = 128, height: int = 128,
                    patch: int = 8) -> np.ndarray:
    """Bool [grid, grid] token mask covering the projected interior volume of `tray`."""
    from matplotlib.path import Path
    from scipy.spatial import ConvexHull

    grid = width // patch
    hx, hy = tray.inner_size[0] / 2, tray.inner_size[1] / 2
    pts = np.array([
        (tray.center[0] + sx * hx, tray.center[1] + sy * hy, z)
        for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, tray.wall_height + pile_h)
    ])
    ndc = _project(cam, width / height, pts)
    px = np.stack([(ndc[:, 0] + 1) / 2 * width, (1 - ndc[:, 1]) / 2 * height], 1)
    hull = Path(px[ConvexHull(px).vertices])
    yy, xx = np.mgrid[0:height, 0:width]
    inside = hull.contains_points(np.stack([xx.ravel() + 0.5, yy.ravel() + 0.5], 1)).reshape(height, width)
    return inside.reshape(grid, patch, grid, patch).mean((1, 3)) >= 0.125


@dataclass(frozen=True)
class SymSceneConfig:
    n_frames: int = 32
    fps: float = 4.0
    width: int = 128
    height: int = 128
    patch: int = 8
    timestep: float = 1.0 / 240.0
    preroll: float = 0.5


def _hsv(rng: np.random.Generator, s: tuple[float, float], v: tuple[float, float], h: float | None = None):
    r, g, b = colorsys.hsv_to_rgb(float(rng.uniform(0, 1) if h is None else h),
                                  float(rng.uniform(*s)), float(rng.uniform(*v)))
    return (float(r), float(g), float(b), 1.0)


def _muted(rng: np.random.Generator, lo: float, hi: float):
    base = float(rng.uniform(lo, hi))
    tint = rng.uniform(-0.04, 0.04, 3)
    rgb = np.clip(base + tint, 0.0, 1.0)
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0)


def sample_sym_scene(rng: np.random.Generator, cfg: SymSceneConfig = SymSceneConfig(),
                     include_glyph: bool = False) -> tuple[Scene, Physics]:
    """Sample a v4b-style tabletop scene where box, hopper, claw_home, and plaque(s) never overlap."""
    wt = 0.008
    box_floor = _hsv(rng, (0.0, 0.35), (0.18, 0.52))
    hop_floor = _hsv(rng, (0.0, 0.35), (0.18, 0.52))
    box = Tray(name="box", center=(-0.21, -0.09), inner_size=(0.34, 0.34), wall_height=0.042,
               wall_thickness=wt, color=box_floor)
    hopper = Tray(name="hopper", center=(0.21, -0.09), inner_size=(0.34, 0.34), wall_height=0.042,
                  wall_thickness=wt, color=hop_floor)
    screen = Screen(center_x=-0.21, y=-0.30, yaw=0.0, width=0.38, height=0.20, thickness=0.01,
                    color=(0.5, 0.5, 0.5, 1.0))

    c = np.asarray(SIGN_CENTER, dtype=float)
    u, v, n = _plaque_basis()
    plaque_pts = np.array([
        c + sx * (SIGN_PLAQUE_HALF[0] + 0.015) * u + sy * (SIGN_PLAQUE_HALF[1] + 0.015) * v + SIGN_PLAQUE_HALF[2] * n
        for sx in (-1, 1) for sy in (-1, 1)
    ])
    gc = np.asarray(GLYPH_CENTER, dtype=float)
    glyph_pts = np.array([
        gc + sx * (GLYPH_PLAQUE_HALF[0] + 0.015) * u + sy * (GLYPH_PLAQUE_HALF[1] + 0.015) * v + GLYPH_PLAQUE_HALF[2] * n
        for sx in (-1, 1) for sy in (-1, 1)
    ])
    box_pts = np.array([
        (box.center[0] + sx * 0.18, box.center[1] + sy * 0.18, z)
        for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, 0.08)
    ])
    hop_pts = np.array([
        (hopper.center[0] + sx * 0.18, hopper.center[1] + sy * 0.18, z)
        for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, 0.08)
    ])

    claw_top_pts = np.array([
        (x, 0.05, TRAVEL_Z_SYM + CLAW_PAD_HALF[2] + CLAW_ROD_LEN_SYM)
        for x in (-0.35, -0.21, -0.07, 0.0, 0.21, 0.35)
    ])

    cam = None
    for _ in range(300):
        az = math.radians(float(rng.uniform(-12.0, 12.0)))
        el = math.radians(float(rng.uniform(35.0, 43.0)))
        dist = float(rng.uniform(1.10, 1.24))
        look = np.array([float(rng.uniform(-0.015, 0.015)), float(rng.uniform(-0.01, 0.02)),
                         float(rng.uniform(0.13, 0.16))])
        pos = look + dist * np.array([math.cos(el) * math.sin(az), -math.cos(el) * math.cos(az), math.sin(el)])
        cand = Camera(pos=(float(pos[0]), float(pos[1]), float(pos[2])),
                      lookat=(float(look[0]), float(look[1]), float(look[2])),
                      fovy=float(rng.uniform(45.0, 49.0)))
        p_ndc = _project(cand, 1.0, plaque_pts)
        b_ndc = _project(cand, 1.0, box_pts)
        h_ndc = _project(cand, 1.0, hop_pts)
        pts_check = [p_ndc, b_ndc, h_ndc]
        top_min_y = p_ndc[:, 1].min()
        if include_glyph:
            g_ndc = _project(cand, 1.0, glyph_pts)
            pts_check.append(g_ndc)
            top_min_y = min(top_min_y, float(g_ndc[:, 1].min()))
        all_ndc = np.concatenate(pts_check, 0)
        if np.max(np.abs(all_ndc)) > 0.94:
            continue
        # Ensure strict 2D separation between top plaque(s) and trays/claw rod
        if top_min_y <= max(b_ndc[:, 1].max(), h_ndc[:, 1].max()) + 0.08:
            continue
        if _project(cand, 1.0, claw_top_pts)[:, 1].max() > top_min_y - 0.02:
            continue
        cam = cand
        break
    if cam is None:
        raise RuntimeError("failed to sample valid symworld camera framing")

    n_lights = int(rng.integers(1, 3))
    lights = []
    for li in range(n_lights):
        laz = math.radians(float(rng.uniform(210.0, 330.0) if li == 0 else rng.uniform(0.0, 360.0)))
        lel = math.radians(float(rng.uniform(50.0, 82.0)))
        lp = np.array([math.cos(lel) * math.cos(laz), math.cos(lel) * math.sin(laz), math.sin(lel)]) * 2.5
        ld = -lp / np.linalg.norm(lp)
        inten = float(rng.uniform(0.45, 0.72))
        tint = rng.uniform(-0.06, 0.06, 3)
        lights.append(Light(pos=tuple(float(x) for x in lp), dir=tuple(float(x) for x in ld),
                            diffuse=tuple(float(x) for x in np.clip(inten + tint, 0.1, 1.0)), castshadow=True))
    bg = _muted(rng, 0.10, 0.35)[:3]
    table_color = _muted(rng, 0.35, 0.75)
    amb = float(rng.uniform(0.28, 0.44))
    scene = Scene(table_size=(0.8, 0.65), table_color=table_color, background=bg, ambient=(amb, amb, amb),
                  box=box, hopper=hopper, screen=screen, camera=cam, lights=lights)
    phys = Physics(timestep=cfg.timestep, preroll=cfg.preroll, claw_home=CLAW_HOME_SYM, claw_travel_z=TRAVEL_Z_SYM)
    return scene, phys


def _small_hopper_grid(tray: Tray, rng: np.random.Generator, count: int) -> list[tuple[float, float]]:
    """Up to 16 well-separated positions inside a 4x4 grid (center spacing 0.072 m, for mixed-size E-GiveN)."""
    if count > 16:
        raise ValueError(f"4x4 hopper grid holds at most 16 objects, got {count}")
    span = min(tray.inner_size[0], tray.inner_size[1]) / 2 - 0.045
    coords = np.linspace(-span, span, 4)
    cells = [(tray.center[0] + float(x), tray.center[1] + float(y)) for y in coords for x in coords]
    perm = rng.permutation(len(cells))[:count]
    return [(float(cells[i][0] + rng.uniform(-0.004, 0.004)),
             float(cells[i][1] + rng.uniform(-0.004, 0.004))) for i in perm]


def _cell_xy_grid(tray: Tray, rng: np.random.Generator, count: int) -> list[tuple[float, float]]:
    """Up to 9 well-separated positions inside a 3x3 tray grid (center spacing 0.11 m >> object diameter)."""
    if count > 9:
        return _small_hopper_grid(tray, rng, count)
    span = min(tray.inner_size[0], tray.inner_size[1]) / 2 - 0.056
    xs = [-span, 0.0, span]
    ys = [-span, 0.0, span]
    cells = [(tray.center[0] + x, tray.center[1] + y) for y in ys for x in xs]
    perm = rng.permutation(len(cells))[:count]
    return [(float(cells[i][0] + rng.uniform(-0.004, 0.004)),
             float(cells[i][1] + rng.uniform(-0.004, 0.004))) for i in perm]


def sample_radii(rng: np.random.Generator, count: int,
                 size_mode: Literal["size_matched", "area_matched", "size_opposed"]) -> list[float]:
    """Object radii for count in 1..8 under the chosen size control regime."""
    if count <= 0:
        return []
    if size_mode == "size_matched":
        base = float(rng.uniform(0.027, 0.036))
        return [float(np.clip(base * rng.uniform(0.88, 1.12), 0.023, 0.042)) for _ in range(count)]
    if size_mode == "area_matched":
        base = float(np.clip(0.049 / math.sqrt(count) * rng.uniform(0.95, 1.05), 0.018, 0.050))
        return [float(np.clip(base * rng.uniform(0.90, 1.10), 0.017, 0.052)) for _ in range(count)]
    if size_mode == "size_opposed":
        # Small N (<= 4) uses big objects; large N (>= 5) uses small objects -> total area decreases with N
        if count <= 4:
            return [float(rng.uniform(0.046, 0.051)) for _ in range(count)]
        return [float(rng.uniform(0.0125, 0.0155)) for _ in range(count)]
    raise ValueError(f"unknown size_mode {size_mode!r}")


def sample_tray_objects(
    rng: np.random.Generator,
    scene: Scene,
    box_count: int,
    hopper_count: int,
    size_mode: Literal["size_matched", "area_matched", "size_opposed"],
    hopper_size_mode: Literal["size_matched", "area_matched", "size_opposed"] = "size_matched",
    start_id: int = 0,
    shapes: tuple[str, ...] = ("sphere", "box", "cylinder"),
) -> tuple[list[ObjectSpec], list[tuple[float, float]]]:
    """Create non-overlapping settled objects in box and hopper, plus free 3x3 drop slots in box."""
    pal_mode = str(rng.choice(["random", "single", "two"]))
    shared_hues = [float(rng.uniform(0, 1)) for _ in range(2)]

    def pick_color(avoid_rgba):
        for _ in range(60):
            if pal_mode == "single":
                col = _hsv(rng, (0.50, 0.88), (0.60, 0.94), shared_hues[0])
            elif pal_mode == "two":
                col = _hsv(rng, (0.50, 0.88), (0.60, 0.94), shared_hues[int(rng.integers(0, 2))])
            else:
                col = _hsv(rng, (0.48, 0.90), (0.60, 0.95))
            if float(np.linalg.norm(np.subtract(col[:3], avoid_rgba[:3]))) >= 0.25:
                return col
        return col

    specs: list[ObjectSpec] = []
    oid = start_id
    all_box_cells = _cell_xy_grid(scene.box, rng, 9)
    box_xys = all_box_cells[:box_count]
    free_box_xys = all_box_cells[box_count:]

    for (x, y), r in zip(box_xys, sample_radii(rng, box_count, size_mode)):
        sh = str(rng.choice(list(shapes)))
        sz = _size_for(sh, r)
        z = scene.box.wall_thickness + _z_extent(sh, sz) + 0.002
        specs.append(ObjectSpec(
            id=oid, shape=sh, size=sz, color=pick_color(scene.box.color),
            mass=max(0.02, 1200.0 * _volume(sh, sz)), start_region="box", start_pos=(x, y, z),
        ))
        oid += 1

    hop_xys = _cell_xy_grid(scene.hopper, rng, hopper_count)
    for (x, y), r in zip(hop_xys, sample_radii(rng, hopper_count, hopper_size_mode)):
        sh = str(rng.choice(list(shapes)))
        sz = _size_for(sh, r)
        z = scene.hopper.wall_thickness + _z_extent(sh, sz) + 0.002
        specs.append(ObjectSpec(
            id=oid, shape=sh, size=sz, color=pick_color(scene.hopper.color),
            mass=max(0.02, 1200.0 * _volume(sh, sz)), start_region="hopper", start_pos=(x, y, z),
        ))
        oid += 1

    return specs, free_box_xys


def _f(v) -> str:
    return " ".join(f"{x:.6g}" for x in v)


def _tray_xml(tr: Tray) -> str:
    cx, cy = tr.center
    hx, hy = tr.inner_size[0] / 2, tr.inner_size[1] / 2
    t, h = tr.wall_thickness, tr.wall_height
    rgba = _f(tr.color)
    parts = [f'<geom name="{tr.name}_floor" type="box" pos="{cx} {cy} {t / 2}" size="{hx + t} {hy + t} {t / 2}" rgba="{rgba}" material="flat"/>']
    walls = [
        (cx, cy + hy + t / 2, hx + t, t / 2), (cx, cy - hy - t / 2, hx + t, t / 2),
        (cx + hx + t / 2, cy, t / 2, hy), (cx - hx - t / 2, cy, t / 2, hy),
    ]
    for i, (x, y, sx, sy) in enumerate(walls):
        parts.append(f'<geom name="{tr.name}_wall{i}" type="box" pos="{x} {y} {h / 2}" size="{sx} {sy} {h / 2}" rgba="{rgba}" material="flat"/>')
    return "\n".join(parts)


def build_sym_mjcf(scene: Scene, objects: list[ObjectSpec], physics: Physics, clip: Clip,
                   show_glyph_plaque: bool = False, n_glyph_faces: int = 9,
                   show_rem_sign: bool = False) -> str:
    lights = "\n".join(
        f'<light directional="true" pos="{_f(l.pos)}" dir="{_f(l.dir)}" diffuse="{_f(l.diffuse)}" '
        f'specular="0 0 0" castshadow="{"true" if l.castshadow else "false"}"/>' for l in scene.lights
    )
    objs = []
    for o in objects:
        if o.shape == "sphere":
            g = f'type="sphere" size="{o.size[0]}"'
        elif o.shape == "box":
            g = f'type="box" size="{_f(o.size)}"'
        else:
            g = f'type="cylinder" size="{_f(o.size)}"'
        objs.append(
            f'<body name="obj{o.id}" pos="{_f(o.start_pos)}" quat="{_f(o.start_quat)}"><freejoint name="obj{o.id}"/>'
            f'<geom name="obj{o.id}" {g} rgba="{_f(o.color)}" mass="{o.mass:.6g}" material="flat"/></body>'
        )
    welds = "\n".join(
        f'<weld name="grip{o.id}" body1="claw" body2="obj{o.id}" active="false" solref="0.004 1"/>'
        for o in objects
    )
    tw, th = scene.table_size
    c = scene.camera
    hx, hy, hz = CLAW_PAD_HALF

    u, v, n = _plaque_basis()
    plaque_q = _quat_from_basis(u, v, n)
    palm_p = np.asarray(SIGN_CENTER, dtype=float) + n * (SIGN_PLAQUE_HALF[2] + SIGN_PALM_RADIUS * 0.55)
    fingers_xml = "\n".join(
        f'<body name="sign_f{i}" mocap="true" pos="{_f(SIGN_CENTER)}">'
        f'<geom name="sign_f{i}" type="capsule" size="{SIGN_FINGER_RADIUS} {SIGN_FINGER_HALF_LEN}" '
        f'rgba="{_f(SIGN_FINGER_RGBA)}" material="flat" contype="0" conaffinity="0"/></body>'
        for i in range(SIGN_NUM_FINGERS)
    )
    glyph_assets_xml = ""
    glyph_bodies_xml = ""
    if show_glyph_plaque:
        gx, gy, gz = GLYPH_PLAQUE_HALF
        glyph_assets_xml = "\n".join(
            f'<texture name="glyph_tex_{k}" type="2d" builtin="flat" rgb1="0.94 0.94 0.96" width="{GLYPH_TEX_SIZE}" height="{GLYPH_TEX_SIZE}"/>\n'
            f'<material name="glyph_mat_{k}" texture="glyph_tex_{k}" texuniform="false" rgba="1 1 1 1" specular="0" shininess="0" reflectance="0"/>'
            for k in range(n_glyph_faces)
        )
        glyph_faces = "\n".join(
            f'<body name="glyph_face_{k}" mocap="true" pos="0 0 {RESERVE_Z - 0.5}" quat="{_f(plaque_q)}">'
            f'<geom name="glyph_face_{k}" type="box" size="{gx * 0.94} {gy * 0.94} 0.001" '
            f'material="glyph_mat_{k}" contype="0" conaffinity="0"/></body>'
            for k in range(n_glyph_faces)
        )
        glyph_bodies_xml = (
            f'<body name="glyph_plaque" pos="{_f(GLYPH_CENTER)}" quat="{_f(plaque_q)}">\n'
            f'  <geom name="glyph_plaque" type="box" size="{_f(GLYPH_PLAQUE_HALF)}" rgba="{_f(GLYPH_BG_RGBA)}" material="flat" contype="0" conaffinity="0"/>\n'
            f'</body>\n{glyph_faces}'
        )
    rem_bodies_xml = ""
    if show_rem_sign:
        rem_plaque_xml = (
            "" if show_glyph_plaque else
            f'<body name="rem_plaque" pos="{_f(GLYPH_CENTER)}" quat="{_f(plaque_q)}">\n'
            f'  <geom name="rem_plaque" type="box" size="{_f(SIGN_PLAQUE_HALF)}" rgba="{_f(SIGN_PLAQUE_RGBA)}" material="flat" contype="0" conaffinity="0"/>\n'
            f'</body>\n'
        )
        rem_palm_p = np.asarray(GLYPH_CENTER, dtype=float) + n * (SIGN_PLAQUE_HALF[2] + SIGN_PALM_RADIUS * 0.55)
        rem_fingers_xml = "\n".join(
            f'<body name="rem_f{i}" mocap="true" pos="{_f(GLYPH_CENTER)}">'
            f'<geom name="rem_f{i}" type="capsule" size="{SIGN_FINGER_RADIUS} {SIGN_FINGER_HALF_LEN}" '
            f'rgba="{_f(SIGN_FINGER_RGBA)}" material="flat" contype="0" conaffinity="0"/></body>'
            for i in range(SIGN_NUM_FINGERS)
        )
        rem_bodies_xml = (
            f'{rem_plaque_xml}'
            f'<body name="rem_palm" mocap="true" pos="{_f(rem_palm_p)}">'
            f'<geom name="rem_palm" type="sphere" size="{SIGN_PALM_RADIUS}" rgba="{_f(SIGN_PALM_RGBA)}" material="flat" contype="0" conaffinity="0"/></body>\n'
            f'{rem_fingers_xml}'
        )
    return f"""<mujoco model="symworld">
  <option timestep="{physics.timestep}" integrator="implicitfast" cone="elliptic"/>
  <visual>
    <global offwidth="{max(clip.width, 64)}" offheight="{max(clip.height, 64)}"/>
    <headlight ambient="{_f(scene.ambient)}" diffuse="0 0 0" specular="0 0 0"/>
    <quality shadowsize="2048"/>
    <map znear="0.01"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="flat" rgb1="{_f(scene.background)}" rgb2="{_f(scene.background)}" width="16" height="16"/>
    <material name="flat" specular="0" shininess="0" reflectance="0"/>
    {glyph_assets_xml}
  </asset>
  <default>
    <geom friction="0.9 0.02 0.01" condim="6" solref="0.004 1"/>
  </default>
  <worldbody>
    {lights}
    <camera name="cam" mode="targetbody" target="lookat" pos="{_f(c.pos)}" fovy="{c.fovy}"/>
    <body name="lookat" pos="{_f(c.lookat)}"/>
    <geom name="table" type="box" pos="0 0 -0.025" size="{tw} {th} 0.025" rgba="{_f(scene.table_color)}" material="flat"/>
    {_tray_xml(scene.box)}
    {_tray_xml(scene.hopper)}
    <geom name="reserve_platform" type="box" pos="0 0 {RESERVE_Z - 0.05}" size="1 1 0.05" rgba="0 0 0 1"/>
    <body name="sign_plaque" pos="{_f(SIGN_CENTER)}" quat="{_f(plaque_q)}">
      <geom name="sign_plaque" type="box" size="{_f(SIGN_PLAQUE_HALF)}" rgba="{_f(SIGN_PLAQUE_RGBA)}" material="flat" contype="0" conaffinity="0"/>
    </body>
    <body name="sign_palm" pos="{_f(palm_p)}">
      <geom name="sign_palm" type="sphere" size="{SIGN_PALM_RADIUS}" rgba="{_f(SIGN_PALM_RGBA)}" material="flat" contype="0" conaffinity="0"/>
    </body>
    {fingers_xml}
    {glyph_bodies_xml}
    {rem_bodies_xml}
    <body name="claw" mocap="true" pos="{_f(physics.claw_home)}">
      <geom name="claw_pad" type="box" size="{hx} {hy} {hz}" rgba="0.15 0.15 0.17 1" material="flat" contype="0" conaffinity="0"/>
      <geom name="claw_rod" type="cylinder" pos="0 0 {hz + CLAW_ROD_LEN_SYM / 2}" size="{CLAW_ROD_RADIUS} {CLAW_ROD_LEN_SYM / 2}" rgba="0.15 0.15 0.17 1" material="flat" contype="0" conaffinity="0"/>
    </body>
    {"".join(objs)}
  </worldbody>
  <equality>
    {welds}
  </equality>
</mujoco>"""


class _SymClawController(ClawController):
    """Extends ClawController with optional explicit `transfer_oids` order while defaulting to pick_topmost."""

    def __init__(self, ep: Episode, get_poses, grasp, release, transfer_oids: list[int] | None = None):
        super().__init__(ep, get_poses, grasp, release)
        self._explicit_oids = list(transfer_oids) if transfer_oids is not None else None

    def _resolve_target(self, i: int, name: str, tr: Transfer):
        if name == "approach" and self._explicit_oids is not None:
            self.target_oid = self._explicit_oids[i]
            p, _ = self.get_poses()[self.target_oid]
            return (p[0], p[1], self.travel_z)
        return super()._resolve_target(i, name, tr)


class SymWorldRenderer:
    """Renders 32-frame Stage-2/3/4 clips and static candidate blocks on CPU MuJoCo."""

    def __init__(self, scene: Scene, objects: list[ObjectSpec], physics: Physics, cfg: SymSceneConfig = SymSceneConfig(),
                 transfers: list[Transfer] | None = None, sign_schedule: list[tuple[float, float, int]] | None = None,
                 point_schedule: list[tuple[int, float, float]] | None = None,
                 transfer_oids: list[int] | None = None,
                 show_glyph_plaque: bool = False,
                 glyph_schedule: list[tuple[float, float, int]] | None = None,
                 glyph_textures: dict[int, np.ndarray] | None = None,
                 show_rem_sign: bool = False,
                 rem_sign_schedule: list[tuple[float, float, int | None]] | None = None):
        self.scene = scene
        self.objects = objects
        self.physics = physics
        self.cfg = cfg
        self.clip = Clip(n_frames=cfg.n_frames, fps=cfg.fps, width=cfg.width, height=cfg.height)
        self.transfers = sorted(transfers or [], key=lambda t: t.t_start)
        self.sign_schedule = sorted(sign_schedule or [], key=lambda x: x[0])
        self.point_schedule = sorted(point_schedule or [], key=lambda x: x[1])
        self.show_glyph_plaque = bool(show_glyph_plaque or glyph_schedule is not None)
        self.glyph_schedule = sorted(glyph_schedule or [], key=lambda x: x[0])
        self.show_rem_sign = bool(show_rem_sign or rem_sign_schedule is not None)
        self.rem_sign_schedule = sorted(rem_sign_schedule or [], key=lambda x: x[0])

        self.n_glyph_faces = max(9, max(glyph_textures) + 1) if glyph_textures else 9

        self.m = mujoco.MjModel.from_xml_string(
            build_sym_mjcf(scene, objects, physics, self.clip,
                           show_glyph_plaque=self.show_glyph_plaque, n_glyph_faces=self.n_glyph_faces,
                           show_rem_sign=self.show_rem_sign)
        )
        self.d = mujoco.MjData(self.m)
        self.obj_body = {o.id: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"obj{o.id}") for o in objects}
        self.weld = {o.id: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, f"grip{o.id}") for o in objects}
        self.claw_mocap = self.m.body_mocapid[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "claw")]
        self.finger_mocap = [
            self.m.body_mocapid[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"sign_f{i}")]
            for i in range(SIGN_NUM_FINGERS)
        ]
        self.cam = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "cam")

        lut = np.full(self.m.ngeom + 1, SEG_BG, dtype=np.uint8)
        for o in objects:
            lut[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, f"obj{o.id}")] = o.id + 1
        for gname in ("claw_pad", "claw_rod"):
            lut[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, gname)] = SEG_CLAW
        for gname in ("sign_plaque", "sign_palm", *(f"sign_f{i}" for i in range(SIGN_NUM_FINGERS))):
            lut[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, gname)] = SEG_SIGN
        lut[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "box_floor")] = SEG_BOX_FLOOR

        self.glyph_mocap: list[int] = []
        if self.show_glyph_plaque:
            u_g, v_g, n_g = _plaque_basis()
            self._glyph_active_pos = np.asarray(GLYPH_CENTER, dtype=float) + n_g * (GLYPH_PLAQUE_HALF[2] + 0.0012)
            self._glyph_active_quat = _quat_from_basis(u_g, v_g, n_g)
            self._glyph_hide_pos = np.array([0.0, 0.0, RESERVE_Z - 0.5], dtype=float)
            textures = glyph_textures if glyph_textures is not None else make_glyph_textures(
                {"font_file": FONT_A_FILES[0]}
            )
            lut[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "glyph_plaque")] = SEG_GLYPH
            for k in range(self.n_glyph_faces):
                self.glyph_mocap.append(
                    self.m.body_mocapid[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"glyph_face_{k}")]
                )
                lut[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, f"glyph_face_{k}")] = SEG_GLYPH
                tid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_TEXTURE, f"glyph_tex_{k}")
                th, tw = int(self.m.tex_height[tid]), int(self.m.tex_width[tid])
                nc = int(self.m.tex_nchannel[tid])
                adr = int(self.m.tex_adr[tid])
                img = textures[k]
                if img.shape[:2] != (th, tw):
                    img = np.asarray(Image.fromarray(img).resize((tw, th), Image.Resampling.BILINEAR))
                if nc == 4:
                    rgba = np.concatenate([img, np.full((th, tw, 1), 255, dtype=np.uint8)], axis=-1)
                    self.m.tex_data[adr:adr + th * tw * nc] = rgba.reshape(-1)
                else:
                    self.m.tex_data[adr:adr + th * tw * nc] = img[..., :nc].reshape(-1)
        self.rem_palm_mocap: int | None = None
        self.rem_finger_mocap: list[int] = []
        if self.show_rem_sign:
            _, _, n_r = _plaque_basis()
            self._rem_active_palm_pos = np.asarray(GLYPH_CENTER, dtype=float) + n_r * (SIGN_PLAQUE_HALF[2] + SIGN_PALM_RADIUS * 0.55)
            self._rem_hide_pos = np.array([0.0, 0.0, RESERVE_Z - 0.5], dtype=float)
            self.rem_palm_mocap = self.m.body_mocapid[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "rem_palm")]
            self.rem_finger_mocap = [
                self.m.body_mocapid[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"rem_f{i}")]
                for i in range(SIGN_NUM_FINGERS)
            ]
            rem_geoms = ["rem_palm", *(f"rem_f{i}" for i in range(SIGN_NUM_FINGERS))]
            if not self.show_glyph_plaque:
                rem_geoms.append("rem_plaque")
            for gname in rem_geoms:
                lut[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, gname)] = SEG_REM_SIGN
        self.seg_lut = lut

        self.ep_stub = Episode(
            episode_id="sym", seed=0, episode_type="transfer", split="train", scene=scene, objects=objects,
            actions=list(self.transfers), clip=self.clip, physics=physics, meta={},
        )
        self.claw = _SymClawController(self.ep_stub, self._poses, self._grasp, self._release, transfer_oids)
        self.held: set[int] = set()

        self.m.vis.quality.offsamples = 4
        self.renderer = mujoco.Renderer(self.m, cfg.height, cfg.width)
        self.m.vis.quality.offsamples = 0
        self.seg_renderer = mujoco.Renderer(self.m, cfg.height, cfg.width)
        self.seg_renderer.enable_segmentation_rendering()

        mujoco.mj_forward(self.m, self.d)
        n_pre = int(round(physics.preroll / physics.timestep))
        for _ in range(n_pre):
            mujoco.mj_step(self.m, self.d)
        self.d.time = 0.0
        self.t = 0.0
        self._apply_mechanics(0.0)
        mujoco.mj_forward(self.m, self.d)

    def _poses(self) -> dict[int, tuple]:
        return {oid: (tuple(self.d.xpos[b]), tuple(self.d.xquat[b])) for oid, b in self.obj_body.items()}

    def _grasp(self, oid: int) -> None:
        b, e = self.obj_body[oid], self.weld[oid]
        claw_pos = self.d.mocap_pos[self.claw_mocap]
        self.m.eq_data[e, 0:3] = 0.0
        self.m.eq_data[e, 3:6] = self.d.xpos[b] - claw_pos
        self.m.eq_data[e, 6:10] = self.d.xquat[b]
        self.d.eq_active[e] = 1
        self.held.add(oid)

    def _release(self, oid: int) -> None:
        self.d.eq_active[self.weld[oid]] = 0
        self.held.discard(oid)

    def set_sign(self, sign_id: int) -> None:
        for mid, (pos, quat) in zip(self.finger_mocap, sign_finger_poses(sign_id)):
            self.d.mocap_pos[mid] = pos
            self.d.mocap_quat[mid] = quat

    def set_rem_sign(self, rem_id: int | None) -> None:
        if not self.show_rem_sign or self.rem_palm_mocap is None:
            return
        if rem_id is None:
            self.d.mocap_pos[self.rem_palm_mocap] = self._rem_hide_pos
            for mid in self.rem_finger_mocap:
                self.d.mocap_pos[mid] = self._rem_hide_pos
            return
        self.d.mocap_pos[self.rem_palm_mocap] = self._rem_active_palm_pos
        for mid, (pos, quat) in zip(self.rem_finger_mocap, sign_finger_poses(rem_id, center=GLYPH_CENTER)):
            self.d.mocap_pos[mid] = pos
            self.d.mocap_quat[mid] = quat

    def _rem_sign_at(self, t: float) -> int | None:
        for a, b, s in self.rem_sign_schedule:
            if a - 1e-6 <= t < b - 1e-6:
                return s
        if self.show_glyph_plaque and self._glyph_at(t) > 0:
            return None
        return 0

    def _sign_at(self, t: float) -> int:
        cur = 0
        for a, b, s in self.sign_schedule:
            if a - 1e-6 <= t < b - 1e-6:
                return s
            if t >= b - 1e-6:
                cur = 0
        return cur

    def _point_pos_at(self, t: float) -> tuple[float, float, float]:
        """Smooth claw hover path across `point_schedule` [(oid, t_start, t_end), ...]."""
        home = self.physics.claw_home
        if not self.point_schedule:
            return home
        poses = self._poses()
        shapes = {o.id: o for o in self.objects}

        def target_above(oid: int) -> tuple[float, float, float]:
            if oid < 0:
                # Neutral hover point above center of empty/single-object box
                return (self.scene.box.center[0], self.scene.box.center[1], 0.14)
            p, q = poses[oid]
            o = shapes[oid]
            return (float(p[0]), float(p[1]), float(p[2]) + z_extent(o.shape, o.size, q) + 0.042)

        first_oid, first_t0, _ = self.point_schedule[0]
        if t < first_t0:
            return home
        for idx, (oid, t0, t1) in enumerate(self.point_schedule):
            if t0 <= t < t1:
                u = (t - t0) / max(1e-6, t1 - t0)
                if idx == 0:
                    prev = home
                else:
                    prev = target_above(self.point_schedule[idx - 1][0])
                nxt = target_above(oid)
                # Move during the first 55% of the slot, then hold steady over target object
                s = smoothstep(min(1.0, u / 0.55))
                if idx > 0 and prev != nxt:
                    arc = 0.03 * math.sin(math.pi * s)
                    p = lerp3(prev, nxt, s)
                    return (p[0], p[1], p[2] + arc)
                return lerp3(prev, nxt, s)
        # Retreat cleanly back to claw_home after last pointed object
        last_oid, _, last_t1 = self.point_schedule[-1]
        prev = target_above(last_oid)
        s = smoothstep((t - last_t1) / 0.45)
        return lerp3(prev, home, s)

    def set_glyph(self, glyph_id: int) -> None:
        if not self.show_glyph_plaque:
            return
        if not 0 <= glyph_id < len(self.glyph_mocap):
            raise ValueError(f"glyph_id must be in 0..{len(self.glyph_mocap) - 1}, got {glyph_id}")
        for k, mid in enumerate(self.glyph_mocap):
            if k == glyph_id:
                self.d.mocap_pos[mid] = self._glyph_active_pos
                self.d.mocap_quat[mid] = self._glyph_active_quat
            else:
                self.d.mocap_pos[mid] = self._glyph_hide_pos

    def _glyph_at(self, t: float) -> int:
        for a, b, g in self.glyph_schedule:
            if a - 1e-6 <= t < b - 1e-6:
                return g
        return 0

    def _apply_mechanics(self, t: float) -> None:
        self.set_sign(self._sign_at(t))
        if self.show_glyph_plaque:
            self.set_glyph(self._glyph_at(t))
        if self.show_rem_sign:
            self.set_rem_sign(self._rem_sign_at(t))
        if self.transfers:
            self.d.mocap_pos[self.claw_mocap] = self.claw.update(t)
        else:
            self.d.mocap_pos[self.claw_mocap] = self._point_pos_at(t)

    def step_to(self, t: float) -> None:
        dt = self.physics.timestep
        while self.t + dt / 2 < t:
            self._apply_mechanics(self.t + dt)
            mujoco.mj_step(self.m, self.d)
            self.t += dt
        mujoco.mj_forward(self.m, self.d)

    def render_frame(self) -> tuple[np.ndarray, np.ndarray]:
        self.renderer.update_scene(self.d, camera=self.cam)
        rgb = self.renderer.render().copy()
        self.seg_renderer.update_scene(self.d, camera=self.cam)
        raw = self.seg_renderer.render()
        ids, types = raw[..., 0], raw[..., 1]
        geom = np.where(types == int(mujoco.mjtObj.mjOBJ_GEOM), ids, self.m.ngeom)
        geom = np.where(geom < 0, self.m.ngeom, geom)
        return rgb, self.seg_lut[geom]

    def box_object_ids(self) -> list[int]:
        poses = self._poses()
        return [oid for oid, (pos, _) in poses.items() if classify_region(self.ep_stub, pos, oid in self.held) == "box"]

    def render_clip(self) -> tuple[np.ndarray, np.ndarray, int]:
        frames, segs = [], []
        for t in self.clip.frame_times():
            self.step_to(t)
            rgb, sg = self.render_frame()
            frames.append(rgb)
            segs.append(sg)
        final_count = len(self.box_object_ids())
        return np.stack(frames), np.stack(segs), final_count

    def close(self) -> None:
        self.renderer.close()
        self.seg_renderer.close()


def render_sign_candidates(scene: Scene, objects: list[ObjectSpec], physics: Physics,
                           cfg: SymSceneConfig = SymSceneConfig(),
                           sign_ids: tuple[int, ...] = tuple(range(1, 9)),
                           show_rem_sign: bool = False, rem_sign_id: int = 0) -> np.ndarray:
    """Fast static rendering of candidate signs S_1..S_8 in slots 6..7 ([len(sign_ids), 8, H, W, 3])."""
    r = SymWorldRenderer(scene, objects, physics, cfg=cfg, show_rem_sign=show_rem_sign)
    try:
        out = []
        for sid in sign_ids:
            r.set_sign(sid)
            if show_rem_sign:
                r.set_rem_sign(rem_sign_id)
            r.d.mocap_pos[r.claw_mocap] = physics.claw_home
            mujoco.mj_forward(r.m, r.d)
            rgb, _ = r.render_frame()
            # 8 identical settled frames covering slots 6..7 (2 tubelet slots)
            out.append(np.broadcast_to(rgb[None], (8, cfg.height, cfg.width, 3)).copy())
        return np.stack(out)
    finally:
        r.close()


def render_rem_candidates(scene: Scene, objects: list[ObjectSpec], physics: Physics,
                          cfg: SymSceneConfig = SymSceneConfig(),
                          sign_ids: tuple[int, ...] = tuple(range(0, 9)),
                          left_sign_id: int = 0) -> np.ndarray:
    """Fast static rendering of candidate remainder signs S_0..S_8 on the right plaque ([len(sign_ids), 8, H, W, 3])."""
    r = SymWorldRenderer(scene, objects, physics, cfg=cfg, show_rem_sign=True)
    try:
        out = []
        for rid in sign_ids:
            r.set_sign(left_sign_id)
            r.set_rem_sign(rid)
            r.d.mocap_pos[r.claw_mocap] = physics.claw_home
            mujoco.mj_forward(r.m, r.d)
            rgb, _ = r.render_frame()
            out.append(np.broadcast_to(rgb[None], (8, cfg.height, cfg.width, 3)).copy())
        return np.stack(out)
    finally:
        r.close()


def render_dualreg_frame(scene: Scene, objects: list[ObjectSpec], physics: Physics,
                         left_sign: int, right_sign: int,
                         cfg: SymSceneConfig = SymSceneConfig()) -> np.ndarray:
    """Render a single [H, W, 3] frame with dual plaques showing (left_sign, right_sign)."""
    r = SymWorldRenderer(scene, objects, physics, cfg=cfg, show_rem_sign=True)
    try:
        r.set_sign(left_sign)
        r.set_rem_sign(right_sign)
        r.d.mocap_pos[r.claw_mocap] = physics.claw_home
        mujoco.mj_forward(r.m, r.d)
        rgb, _ = r.render_frame()
        return rgb
    finally:
        r.close()


def measure_glyph_ink_and_l2(
    cands_0_to_n: np.ndarray,
    plaque_mask: np.ndarray,
    token_px_mask: np.ndarray,
) -> tuple[list[float], float, float]:
    """Measure normalized continuous ink fraction per symbol 1..n-1 and min pairwise L2 (token & plaque regions).

    `cands_0_to_n` accepts [n, H, W, 3] (n >= 9; index 0 = blank card G_0, 1..n-1 = symbols) or 5D [n, T, H, W, 3].
    Dividing continuous darkness by `plaque_mask.sum()` removes camera-distance scaling across scenes.
    """
    imgs = cands_0_to_n[:, 0] if cands_0_to_n.ndim == 5 else cands_0_to_n
    n = int(imgs.shape[0])
    if n < 9:
        raise ValueError(f"expected at least 9 cards (G_0..G_8), got shape {imgs.shape}")
    bg_lum = float(imgs[0, plaque_mask].mean())
    fg_min = float(min(np.percentile(imgs[k, plaque_mask].mean(-1), 2) for k in range(1, n)))
    denom = max(1.0, bg_lum - fg_min)
    plq_area = float(max(1, int(plaque_mask.sum())))

    ink_fracs: list[float] = []
    for k in range(1, n):
        lum = imgs[k, plaque_mask].mean(-1)
        darkness = np.clip((bg_lum - lum) / denom, 0.0, 1.0).sum()
        ink_fracs.append(float(darkness) / plq_area)

    ft = imgs[1:, token_px_mask].astype(np.float32) / 255.0
    fp = imgs[1:, plaque_mask].astype(np.float32) / 255.0
    n_fg = n - 1
    min_l2_tok = min(
        float(np.sqrt(np.mean((ft[i] - ft[j]) ** 2)))
        for i in range(n_fg) for j in range(i + 1, n_fg)
    )
    min_l2_plq = min(
        float(np.sqrt(np.mean((fp[i] - fp[j]) ** 2)))
        for i in range(n_fg) for j in range(i + 1, n_fg)
    )
    return ink_fracs, min_l2_tok, min_l2_plq


def render_box_candidates(scene: Scene, candidate_objects_list: list[list[ObjectSpec]], physics: Physics,
                          cfg: SymSceneConfig = SymSceneConfig(), sign_id: int = 0) -> tuple[np.ndarray, list[int]]:
    """Fast static rendering of settled k=1..8 candidate endings in slots 6..7 ([K, 8, H, W, 3], area_px list)."""
    out, areas = [], []
    for objs in candidate_objects_list:
        r = SymWorldRenderer(scene, objs, physics, cfg=cfg)
        try:
            r.set_sign(sign_id)
            r.d.mocap_pos[r.claw_mocap] = physics.claw_home
            mujoco.mj_forward(r.m, r.d)
            rgb, seg = r.render_frame()
            box_obj_ids = {o.id + 1 for o in objs if o.start_region == "box"}
            area = int(np.isin(seg, list(box_obj_ids)).sum()) if box_obj_ids else 0
            areas.append(area)
            out.append(np.broadcast_to(rgb[None], (8, cfg.height, cfg.width, 3)).copy())
        finally:
            r.close()
    return np.stack(out), areas


def render_glyph_candidates(scene: Scene, objects: list[ObjectSpec], physics: Physics,
                            glyph_textures: dict[int, np.ndarray],
                            cfg: SymSceneConfig = SymSceneConfig(),
                            glyph_ids: tuple[int, ...] = tuple(range(1, 9)),
                            sign_id: int = 0) -> np.ndarray:
    """Fast static rendering of candidate glyph cards G_1..G_8 in slots 6..7 ([len(glyph_ids), 8, H, W, 3])."""
    r = SymWorldRenderer(
        scene, objects, physics, cfg=cfg,
        show_glyph_plaque=True, glyph_textures=glyph_textures,
    )
    try:
        out = []
        for gid in glyph_ids:
            r.set_sign(sign_id)
            r.set_glyph(gid)
            r.d.mocap_pos[r.claw_mocap] = physics.claw_home
            mujoco.mj_forward(r.m, r.d)
            rgb, _ = r.render_frame()
            out.append(np.broadcast_to(rgb[None], (8, cfg.height, cfg.width, 3)).copy())
        return np.stack(out)
    finally:
        r.close()


def measure_glyph_ink_and_l2(
    cands_0_to_n: np.ndarray,
    plaque_mask: np.ndarray,
    token_px_mask: np.ndarray,
) -> tuple[list[float], float, float]:
    """Measure normalized continuous ink fraction per symbol 1..n-1 and min pairwise L2 (token & plaque regions).

    `cands_0_to_n` accepts [n, H, W, 3] (n >= 9; index 0 = blank card G_0, 1..n-1 = symbols) or 5D [n, T, H, W, 3].
    Dividing continuous darkness by `plaque_mask.sum()` removes camera-distance scaling across scenes.
    """
    imgs = cands_0_to_n[:, 0] if cands_0_to_n.ndim == 5 else cands_0_to_n
    n = int(imgs.shape[0])
    if n < 9:
        raise ValueError(f"expected at least 9 cards (G_0..G_8), got shape {imgs.shape}")
    bg_lum = float(imgs[0, plaque_mask].mean())
    fg_min = float(min(np.percentile(imgs[k, plaque_mask].mean(-1), 2) for k in range(1, n)))
    denom = max(1.0, bg_lum - fg_min)
    plq_area = float(max(1, int(plaque_mask.sum())))

    ink_fracs: list[float] = []
    for k in range(1, n):
        lum = imgs[k, plaque_mask].mean(-1)
        darkness = np.clip((bg_lum - lum) / denom, 0.0, 1.0).sum()
        ink_fracs.append(float(darkness) / plq_area)

    ft = imgs[1:, token_px_mask].astype(np.float32) / 255.0
    fp = imgs[1:, plaque_mask].astype(np.float32) / 255.0
    n_fg = n - 1
    min_l2_tok = min(
        float(np.sqrt(np.mean((ft[i] - ft[j]) ** 2)))
        for i in range(n_fg) for j in range(i + 1, n_fg)
    )
    min_l2_plq = min(
        float(np.sqrt(np.mean((fp[i] - fp[j]) ** 2)))
        for i in range(n_fg) for j in range(i + 1, n_fg)
    )
    return ink_fracs, min_l2_tok, min_l2_plq


def render_glyph_ctx_clips(scene: Scene, physics: Physics, glyph_textures: dict[int, np.ndarray],
                           cfg: SymSceneConfig = SymSceneConfig(),
                           glyph_ids: tuple[int, ...] = tuple(range(1, 9))) -> np.ndarray:
    """Render empty-table slots 0..3 context clips ([len(glyph_ids), 16, H, W, 3]) showing G_1..G_8 on right plaque."""
    r = SymWorldRenderer(
        scene, [], physics, cfg=cfg,
        show_glyph_plaque=True, glyph_textures=glyph_textures,
    )
    try:
        out = []
        for gid in glyph_ids:
            r.set_sign(0)
            r.set_glyph(gid)
            r.d.mocap_pos[r.claw_mocap] = physics.claw_home
            mujoco.mj_forward(r.m, r.d)
            rgb, _ = r.render_frame()
            out.append(np.broadcast_to(rgb[None], (16, cfg.height, cfg.width, 3)).copy())
        return np.stack(out)
    finally:
        r.close()


def measure_glyph_ink_and_l2(
    cands_0_to_n: np.ndarray,
    plaque_mask: np.ndarray,
    token_px_mask: np.ndarray,
) -> tuple[list[float], float, float]:
    """Measure normalized continuous ink fraction per symbol 1..n-1 and min pairwise L2 (token & plaque regions).

    `cands_0_to_n` accepts [n, H, W, 3] (n >= 9; index 0 = blank card G_0, 1..n-1 = symbols) or 5D [n, T, H, W, 3].
    Dividing continuous darkness by `plaque_mask.sum()` removes camera-distance scaling across scenes.
    """
    imgs = cands_0_to_n[:, 0] if cands_0_to_n.ndim == 5 else cands_0_to_n
    n = int(imgs.shape[0])
    if n < 9:
        raise ValueError(f"expected at least 9 cards (G_0..G_8), got shape {imgs.shape}")
    bg_lum = float(imgs[0, plaque_mask].mean())
    fg_min = float(min(np.percentile(imgs[k, plaque_mask].mean(-1), 2) for k in range(1, n)))
    denom = max(1.0, bg_lum - fg_min)
    plq_area = float(max(1, int(plaque_mask.sum())))

    ink_fracs: list[float] = []
    for k in range(1, n):
        lum = imgs[k, plaque_mask].mean(-1)
        darkness = np.clip((bg_lum - lum) / denom, 0.0, 1.0).sum()
        ink_fracs.append(float(darkness) / plq_area)

    ft = imgs[1:, token_px_mask].astype(np.float32) / 255.0
    fp = imgs[1:, plaque_mask].astype(np.float32) / 255.0
    n_fg = n - 1
    min_l2_tok = min(
        float(np.sqrt(np.mean((ft[i] - ft[j]) ** 2)))
        for i in range(n_fg) for j in range(i + 1, n_fg)
    )
    min_l2_plq = min(
        float(np.sqrt(np.mean((fp[i] - fp[j]) ** 2)))
        for i in range(n_fg) for j in range(i + 1, n_fg)
    )
    return ink_fracs, min_l2_tok, min_l2_plq
