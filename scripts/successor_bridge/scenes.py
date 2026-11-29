"""Deterministic small RGB scenes for the first symbolic operator bridge."""

import numpy as np
from functools import lru_cache
from PIL import Image, ImageDraw

START = np.array([1, 2, 0, 1])  # index of k-1, k or k+1
OP = np.array([0, 0, 1, 1])
CORRECT = np.array([0, 1, 0, 1])
PANELS = ("tray_near", "tray_far", "depot_near", "depot_far")


def specs():
    for j, (name, n) in enumerate(
        [("fit", 256), ("demo", 64), *[(x, 128) for x in PANELS]]
    ):
        for i in range(n):
            yield (
                name,
                i,
                121000000 + 10000 * j + i,
                ("depot" if name.startswith("depot") else "tray"),
                (6 if name.endswith("far") else 2) + (i % 2),
            )


@lru_cache(maxsize=256)
def stamp(style, area):
    y, x = np.mgrid[-13:14, -13:14]
    dist = (
        x * x + y * y
        if style == "tray"
        else np.maximum(np.abs(x) / 1.45, np.abs(y)) + 0.0001 * (x * x + y * y)
    )
    ids = np.argsort(dist.ravel(), kind="stable")[:area]
    return np.unravel_index(ids, dist.shape)


def scene(seed, style, k, i, movies=False):
    rng = np.random.default_rng(seed)
    bg = (215, 212, 200) if style == "tray" else (188, 208, 216)
    surface = (184, 163, 130) if style == "tray" else (115, 131, 144)
    ink = tuple(int(x) for x in rng.integers(22, 79, 3))
    base = Image.new("RGB", (128, 128), bg)
    brush = ImageDraw.Draw(base)
    if style == "tray":
        brush.rounded_rectangle(
            (5, 42, 122, 122), radius=10, fill=surface, outline=(110, 93, 78), width=3
        )
    else:
        brush.rectangle((5, 42, 122, 122), fill=surface, outline=(61, 82, 98), width=3)
        for x in (27, 50, 73, 96):
            brush.line((x, 45, x, 119), fill=(134, 147, 155), width=1)
    base = np.array(base)
    centers = np.array([(x, y) for x in (19, 41, 63, 85, 107) for y in (57, 80, 103)])
    total = int(rng.integers(230, 300))
    unit = int(rng.integers(48, 85))
    equal_total = (i // 2) % 2 == 0

    def paint(frame, xy, area):
        y, x = stamp(style, int(area))
        frame[xy[1] + y - 13, xy[0] + x - 13] = ink

    def inventory(n):
        spots = centers[rng.permutation(len(centers))] + rng.integers(
            -2, 3, size=centers.shape
        )
        sizes = np.full(n, total // n if equal_total else unit)
        if equal_total:
            sizes[: total % n] += 1
        img = base.copy()
        for pos, a in zip(spots, sizes, strict=False):
            paint(img, pos, a)
        mask = np.all(img == ink, axis=2)
        return img, spots[n], int(sizes[0]), mask

    items = [inventory(n) for n in (k - 1, k, k + 1, k, k + 1)]
    cards = np.stack([x[0] for x in items])
    masks = np.stack([x[3] for x in items])
    if not movies:
        return cards, masks, None
    # The event film preserves original objects. The two answer cards are independent arrangements.
    films = []
    for covered in (False, True):
        histories = []
        for history, (s, loaded) in enumerate(zip(START, OP)):
            img, drop, a, _ = items[s]
            frames = []
            for t in range(12):
                f = img.copy()
                if loaded and t >= 8:
                    paint(f, drop, a)
                x = int(19 + (drop[0] - 19) * min(t, 8) / 8)
                y = int(22 + (drop[1] - 22) * max(0, min(t, 8) - 4) / 4)
                if 2 <= t < 8:
                    f[y - 5 : y - 2, x - 6 : x + 7] = (86, 73, 65)
                    if loaded:
                        paint(f, (x, y + 3), a)
                if covered and t >= 3:
                    f[42:123, 5:123] = (103, 110, 114)
                frames.append(f)
            histories.append(frames)
        films.append(histories)
    return cards, masks, np.asarray(films, dtype=np.uint8)


def sides(i):
    # Keep candidate order fixed within a layout and balanced within each panel cell.
    return np.full(4, (i // 4) % 2)
