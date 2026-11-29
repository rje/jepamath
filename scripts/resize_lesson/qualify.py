"""Measure the shortcut on the actual pairings sampled by the training objective."""

import argparse, json, hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def run(root, n):
    rows = [
        r
        for c in range(4)
        for r in json.loads((root / f"cell-{c}/manifest.json").read_text())["rows"]
    ]
    assert len(rows) == len({r["seed"] for r in rows}) == n
    a = np.array([r["areas"] for r in rows])
    mat = np.array(
        [
            [np.sum(np.square(v["r1"])) - np.sum(np.square(v["r0"])) for v in r["meta"]]
            for r in rows
        ]
    )
    out = {
        "layouts": n,
        "stocks": n * 8,
        "frames_checked": n * 8 * 2 * 17,
        "min_core": min(r["core"] for r in rows),
        "arms": {},
        "material_gain_fraction": [
            (mat[:, i : i + 4] > 0).mean().item() for i in (0, 4)
        ],
    }
    result = True
    for s, tag in enumerate(["movement", "resizing"]):
        start = a[:, :, s, 0]
        end = a[:, :, s, -1]
        # One before view must pick its own end out of the two stocks, in both assignment directions.
        parts = {}
        for rev in (False, True):
            q, b = (end, start) if rev else (start, end)
            d = np.abs(q[:, :, None] - b[:, None, :])
            diag = np.diagonal(d, axis1=1, axis2=2)
            gap = d - diag[:, :, None]
            hit = (gap > 0) + 0.5 * (gap == 0)
            c = np.arange(8) // 4
            different = ~np.eye(8, dtype=bool)
            stats = {}
            for name, msk in [
                ("all", different),
                ("three", different & (c[:, None] == 0)),
                ("four", different & (c[:, None] == 1)),
                ("same_count", different & (c[:, None] == c)),
                ("different_count", c[:, None] != c),
            ]:
                vals = hit[:, msk].mean(1)
                ids = np.random.default_rng(127505).integers(n, size=(10000, n))
                stats[name] = [
                    float(vals.mean()),
                    *np.quantile(vals[ids].mean(1), [0.025, 0.975]).tolist(),
                ]
                if s:
                    low, high = (0.45, 0.55) if name == "all" else (0.40, 0.60)
                    result &= low <= stats[name][0] <= high
            parts["reverse" if rev else "forward"] = stats
        out["arms"][tag] = parts
    out["valid"] = bool(
        result and all(0.25 <= x <= 0.75 for x in out["material_gain_fraction"])
    )
    out["ordered_pairs_per_layout"] = 56
    (root / "qualification.json").write_text(json.dumps(out, indent=2))
    with np.load(root / "example.npz") as z:
        movies = z["movies"]
    sheet = Image.new("RGB", (6 * 137, 4 * 148 + 25), "#faf9f5")
    draw = ImageDraw.Draw(sheet)
    for j, num in enumerate([0, 3, 6, 10, 13, 16]):
        draw.text((j * 137 + 5, 4), f"Frame {num+1}", fill="black")
    for row, (stock, arm) in enumerate([(0, 0), (0, 1), (4, 0), (4, 1)]):
        y = 25 + row * 148
        for j, num in enumerate([0, 3, 6, 10, 13, 16]):
            sheet.paste(Image.fromarray(movies[stock, arm, num]), (j * 137, y))
        draw.text(
            (5, y + 130),
            f"{3+stock//4} cylinders, "
            + ["movement only", "movement and resizing"][arm],
            fill="black",
        )
    sheet.save(root / "contact.png")
    print(
        out["valid"], out["arms"]["resizing"]["forward"], out["material_gain_fraction"]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("n", type=int)
    a = p.parse_args()
    run(a.root, a.n)
