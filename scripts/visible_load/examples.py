"""Select the first held-out miss of each type, with complete matched context."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scenes import PANELS, sample

FONT = Path("/usr/share/fonts/truetype/dejavu")


def font(size, bold=False):
    f = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(FONT / f), size)


def make(root, dst):
    scores = json.loads((root / "scores.json").read_text())
    for i, panel in enumerate(PANELS):
        rows = []
        for n, seed in enumerate(("plain0", "plain1")):
            with np.load(root / "results" / (seed + ".npz")) as a:
                m = a[panel + "_native"]
            for j, cls in enumerate(("empty", "loaded")):
                ex = scores["panels"][panel][seed]["examples"]
                x = ex.get(cls + "_miss") or ex.get(cls + "_hit")
                if x is None:
                    idx = int(np.flatnonzero(m[:, j] == 0)[0])
                else:
                    idx = x["layout"]
                q, b, roi, _ = sample("test", i, idx)
                margin = m[idx, j]
                pred = "loaded" if margin > 0 else "empty" if margin < 0 else "tie"
                grid_y, grid_x = np.divmod(roi, 16)
                box = (
                    int(grid_x.min() * 8),
                    int(grid_y.min() * 8),
                    int(grid_x.max() * 8 + 7),
                    int(grid_y.max() * 8 + 7),
                )
                rows.append(
                    (n, cls, idx, pred, box, [q[j, 19], b[0, 0, 2], b[0, 1, 2]])
                )
        canvas = Image.new("RGB", (690, 4 * 186 + 37), "#f7f6f2")
        d = ImageDraw.Draw(canvas)
        for x, label in [
            (159, "Last seen"),
            (332, "Empty future"),
            (505, "Loaded future"),
        ]:
            d.text((x, 9), label, fill="#182924", font=font(17, True))
        for row, (n, cls, idx, pred, box, frames) in enumerate(rows):
            y = 34 + row * 186
            d.text((8, y + 11), f"Seed {n}", font=font(18, True), fill="#17231f")
            d.text((8, y + 44), f"True: {cls}", font=font(16), fill="#17231f")
            d.text(
                (8, y + 72),
                f"Chose: {pred}",
                font=font(15, True),
                fill="#83501b" if cls != pred else "#24523e",
            )
            d.text((8, y + 115), f"Layout {idx}", font=font(15), fill="#3d514f")
            for k, fr in enumerate(frames):
                img = Image.fromarray(fr)
                if k:
                    ImageDraw.Draw(img).rectangle(box, outline="#ecb64c", width=1)
                canvas.paste(
                    img.resize((166, 166), Image.Resampling.NEAREST),
                    (159 + 173 * k, y),
                )
        canvas.save(dst / f"visible-load-{panel}.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dst", type=Path)
    a = p.parse_args()
    make(a.root, a.dst)
