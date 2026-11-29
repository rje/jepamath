"""Show the first positive-weight joint-change error for each parent and class."""

from pathlib import Path
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from inventory_static.layout import indices
from inventory_static.qualify import rows


def render(root, out, method="native"):
    items = rows(root / "test")
    ctrl = np.load(root / "test-controls.npz")
    w = ctrl["weights"]
    _, b, qs = indices()
    width = 190
    line = 180
    sheet = Image.new("RGB", (width * 4, 4 * line + 27), "#f8f6f0")
    d = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    for j, label in enumerate(("Decision", "Query", "Three bank", "Four bank")):
        d.text((j * width + 8, 3), label, font=font, fill="black")
    summary = []
    for s in (0, 1):
        scores = np.load(root / "results" / f"plain{s}.npz")[method]
        for c in (0, 1):
            margin = scores[:, 3, c]
            hits = margin * (1 - 2 * c)
            picks = np.argwhere((hits < -1e-12) & (w[:, c].reshape(margin.shape) > 0))
            idx, j, k, l = (
                picks[0]
                if len(picks)
                else np.argwhere(w[:, c].reshape(margin.shape) > 0)[0]
            )
            m = float(margin[idx, j, k, l])
            prediction = "three" if m > 1e-12 else "four" if m < -1e-12 else "tie"
            p, info = items[idx]
            y = 27 + (2 * s + c) * line
            for i, t in enumerate(
                [
                    f"Seed {s}",
                    f"True count {c+3}",
                    f"Chose {prediction}",
                    f"Layout {info['seed']}",
                ]
            ):
                d.text((8, y + 12 + 29 * i), t, font=font, fill="black")
            summary.append(
                dict(
                    seed=s,
                    truth=c + 3,
                    layout=info["seed"],
                    query_setting=int(j),
                    bank_settings=[int(k), int(l)],
                    margin=m,
                )
            )
            with np.load(p) as z:
                for t, i in enumerate((qs[3, c, j, [k, l][c]], b[0, k, 0], b[1, l, 0])):
                    img = z["frames"][i].copy()
                    img[z["hopper"]] = np.median(z["empty"][z["ring"]], 0)
                    sheet.paste(
                        Image.fromarray(img).resize(
                            (170, 170), Image.Resampling.NEAREST
                        ),
                        ((t + 1) * width, y),
                    )
    sheet.save(out)
    return summary


if __name__ == "__main__":
    import json

    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--method", choices=("native", "true"), default="native")
    a = p.parse_args()
    (a.root / "examples.json").write_text(
        json.dumps(render(a.root, a.out, a.method), indent=2)
    )
