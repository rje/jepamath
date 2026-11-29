"""Visible load between pickup and release. All outputs are 128-pixel RGB."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PANELS = ("ordinary_claw", "shifted_claw", "shifted_shuttle")
HERE = Path(__file__).parent


@lru_cache(maxsize=1)
def hardware():
    return np.load(HERE / "hardware.npz")["rgba"]


def layout(split, panel, i):
    base = 122000000 if split == "dev" else 123000000
    # Match material, backdrop and trajectory between the two shifted hardware types.
    rng = np.random.default_rng(base + i)
    shifted = panel > 0
    bg = np.array([175, 194, 185]) + rng.integers(-15, 16, 3)
    if shifted:
        bg = rng.integers(116, 225, 3)
    b = Image.new("RGB", (128, 128), tuple(bg.astype(int)))
    brush = ImageDraw.Draw(b)
    edge = int(rng.integers(69, 92))
    brush.polygon(
        [(0, edge), (128, edge - 5), (128, 127), (0, 127)],
        fill=tuple(rng.integers(81, 158, 3).tolist()),
    )
    brush.rectangle((9, 99, 34, 108), fill=(68, 73, 72))
    if shifted:
        for _ in range(15):
            x, y = rng.integers(128, size=2)
            c = np.clip(bg + rng.integers(-24, 25, 3), 0, 255)
            brush.line((x, y, x + int(rng.integers(5, 28)), y), fill=tuple(c.tolist()))
    sprite = int(rng.integers(0, 8) if split == "dev" else rng.integers(8, 24))
    direction = 1 if i % 2 == 0 else -1
    return dict(
        bg=np.array(b),
        panel=panel,
        head=hardware()[sprite],
        radius=int(rng.integers(4, 8)),
        body=float(rng.uniform(0.75, 1.5)),
        width=int(rng.integers(12, 18)),
        height=int(rng.integers(13, 17)),
        color=rng.integers(24, 172, 3),
        metal=rng.integers(38, 97, 3),
        shape=int(rng.integers(3)),
        path_y=int(rng.integers(29, 54)),
        direction=direction,
        x0=int(rng.integers(16, 31)),
        slope=float(rng.uniform(-0.35, 0.35)),
        seed=base + i,
    )


def patch(L, loaded, j):
    # Continuation examples have independent camera/material nuisance shared across load classes.
    rng = np.random.default_rng(L["seed"] + 100000 * j)
    scale = L["body"] * (1 if j == 0 else rng.uniform(0.80, 1.20))
    bright = 0 if j == 0 else int(rng.integers(-6, 7))
    a = Image.new("RGBA", (47, 49))
    d = ImageDraw.Draw(a)
    c = tuple(np.clip(L["color"] + bright, 0, 255).tolist())
    metal = tuple(np.clip(L["metal"] + bright, 0, 255).tolist())
    if L["panel"] > 0:
        # An inspection backplate moves with the carrier. Cargo and empty plate share its outline.
        w = L["width"] + (0 if j == 0 else int(rng.integers(-3, 4)))
        h = L["height"] + (0 if j == 0 else int(rng.integers(-2, 3)))
        backing = tuple(np.clip(L["metal"] + 27 + bright, 0, 255).tolist())
        d.rounded_rectangle(
            (23 - w, 19 - h, 23 + w, 19 + h), radius=2, fill=backing, outline=metal
        )
        # Vary the texture of the moving hardware independently of cargo and direction.
        stripe_gap = 2 + int(L["seed"] % 9)
        for x in range(24 - w, 23 + w, stripe_gap):
            d.line(
                (x, 21 - h, x, 17 + h),
                fill=tuple(np.clip(L["metal"] - 12 + bright, 0, 255).tolist()),
            )
        if max(abs(np.asarray(c) - backing)) < 35:
            c = tuple((np.asarray(c) + 75).clip(0, 255).tolist())
        for x in (24 - w, 22 + w):
            d.line((x, 10, x, 24), fill=metal)
    if L["panel"] != 2:
        s = L["head"][0 if L["panel"] or not loaded else 1]
        img = Image.fromarray(s).resize(
            (max(3, round(21 * scale)), max(3, round(23 * scale))),
            Image.Resampling.NEAREST,
        )
        a.alpha_composite(img, (23 - img.width // 2, 16 - round(10 * scale)))
    else:
        d.rectangle((8, 13, 38, 16), fill=metal)
        d.line((12, 17, 12, 26, 33, 26), width=3, fill=(29, 38, 43))
        for x in (13, 34):
            d.ellipse((x - 2, 27, x + 2, 31), fill=(33, 41, 45))
    if L["panel"] and loaded:
        r = L["radius"]
        cy = 21
        box = (23 - r, cy - r, 23 + r, cy + r)
        if L["shape"] == 0:
            d.ellipse(box, fill=c)
        elif L["shape"] == 1:
            d.rounded_rectangle(box, radius=2, fill=c)
        else:
            d.polygon([(23, cy - r), (23 + r, cy), (23, cy + r), (23 - r, cy)], fill=c)
        d.line(
            (20, cy - 1, 24, cy - 1),
            fill=tuple(np.clip(np.array(c) + 24, 0, 255).tolist()),
        )
    return np.asarray(a)


def centers(L, t, j):
    # Common pre-load frames, followed by one carrier entering the inspection window.
    rng = np.random.default_rng(L["seed"] + 90000 * j)
    dx, dy = (0, 0) if j == 0 else rng.integers(-1, 2, 2)
    x = L["x0"] + round((t - 4) * 2.7)
    if L["direction"] < 0:
        x = 127 - x
    return x + dx, L["path_y"] + round((t - 12) * L["slope"]) + dy


def frame(L, s, t, j):
    f = L["bg"].copy()
    if t < 4:
        return f
    x, y = centers(L, t, j)
    if L["panel"] != 2:
        f[: max(0, y - 6), x : x + 1] = (43, 45, 44)
    else:
        f[y + 15 : y + 17, :] = (71, 77, 78)
    l, t0 = x - 23, y - 16
    top, left = max(0, t0), max(0, l)
    bottom, right = min(128, t0 + 49), min(128, l + 47)
    sub = s[top - t0 : bottom - t0, left - l : right - l]
    mask = sub[:, :, 3] > 0
    f[top:bottom, left:right][mask] = sub[:, :, :3][mask]
    return f


def sample(split, panel, i, banks=True):
    L = layout(split, panel, i)

    def clips(j, ts):
        return np.stack(
            [
                np.stack([frame(L, im, t, j) for t in ts])
                for im in [patch(L, h, j) for h in (0, 1)]
            ]
        )

    q = clips(0, range(24))
    x, y = centers(L, 22, 0)
    yy, xx = np.mgrid[:16, :16] * 8 + 4
    roi = np.flatnonzero((abs(xx - x) <= 20) & (abs(yy - y - 3) <= 19))
    future = np.stack([clips(j, range(20, 24)) for j in range(1, 5)]) if banks else None
    return q, future, roi, L
