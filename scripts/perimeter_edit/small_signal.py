"""Trace the foreground signal on the added piece in the archived exact edits."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion, label

from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, frame_grid, match
from inventory_static.model import read
from palette_transfer.components import CONNECT, masks


def illustrate(examples, path):
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    canvas = Image.new("RGB", (738, 410), "#f8f6f1")
    draw = ImageDraw.Draw(canvas)
    for col, name in enumerate(
        ["Six-piece tray", "New piece outlined", "Detector foreground"]
    ):
        draw.text((8 + 246 * col, 7), name, fill="#172b25", font=font)
    for row, (pixels, true, prob, caption) in enumerate(examples):
        yy, xx = np.argwhere(true).mean(0).round().astype(int)
        y, x = np.clip([yy - 12, xx - 12], 0, 104)
        start = 35 + 185 * row
        thumb = Image.fromarray(pixels).resize((155, 155), Image.Resampling.NEAREST)
        canvas.paste(thumb, (40, start))
        sx, sy = 155 / 128, 155 / 128
        draw.rectangle(
            (40 + x * sx, start + y * sy, 40 + (x + 24) * sx, start + (y + 24) * sy),
            outline="#ffdf53",
            width=2,
        )
        marked = pixels.copy()
        marked[true & ~binary_erosion(true)] = (255, 223, 83)
        for col, im in enumerate(
            [marked, np.asarray(np.rint(255 * prob), dtype=np.uint8)], 1
        ):
            crop = Image.fromarray(im[y : y + 24, x : x + 24]).resize(
                (155, 155), Image.Resampling.NEAREST
            )
            canvas.paste(crop, (40 + 246 * col, start))
        draw.text((8, start + 156), caption, font=font, fill="#172b25")
    canvas.save(path)


@torch.inference_mode()
def run(root):
    data = root / "trace-input"
    rows = sorted(read(data / "rows.json"))
    lock = read(Path("scripts/perimeter_edit/lock.json"))
    report = {}
    examples = {}
    with np.load(root / "region-swap.npz") as archive:
        assert np.array_equal(archive["ids"], [r[-1] for r in rows])
        for seed in (0, 1):
            enc = patch_encoder(data, seed, lock, "cpu")
            det = Detector().eval()
            det.load_state_dict(
                torch.load(
                    data / f"plain{seed}-wide.pt", weights_only=True, map_location="cpu"
                )["detector"]
            )
            observations = []
            for index, (*_, sid) in enumerate(rows):
                with np.load(data / f"{sid}.npz") as z:
                    images = z["query"][:, 2]
                    keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                    grid = frame_grid(view(images, "gray"), z, enc)
                    probs = det(grid).sigmoid()[:, 0].numpy()
                    for role, (im, prob) in enumerate(zip(images, probs, strict=True)):
                        true = (
                            abs(im.astype(np.int16) - z["query"][role, 0]).max(-1) > 10
                        ) & keep
                        plane = (prob >= 0.5) & keep
                        predicted = masks(plane, True)
                        hit = match(predicted, true[None])
                        archived = archive[f"{seed}_edit_matches"][index, role, 1]
                        assert (
                            hit == archived[0]
                            and true.sum() == archived[1] == archived[2]
                        )
                        cc, n = label(plane, CONNECT)
                        rescue = False
                        for k in np.unique(cc[true]):
                            if not k:
                                continue
                            mask = cc == k
                            if (
                                mask.sum() < 8
                                and (mask & true).sum() >= 0.5 * (mask | true).sum()
                            ):
                                rescue = True
                        observations.append(
                            (int(true.sum()), hit, float(prob[true].max()), rescue)
                        )
                        tag = (
                            "miss"
                            if not hit and true.sum() < 30
                            else "hit"
                            if hit and true.sum() >= 64
                            else None
                        )
                        if seed == 0 and tag and tag not in examples:
                            caption = f"{true.sum()}-pixel addition, " + (
                                "detected" if hit else "missed"
                            )
                            examples[tag] = (im.copy(), true, prob.copy(), caption)
            a = np.array(observations)
            bins = {}
            for lo, hi in [(0, 30), (30, 42), (42, 64), (64, 10000)]:
                area, hit, peak, rescue = a[(a[:, 0] >= lo) & (a[:, 0] < hi)].T
                missed = hit == 0
                bins[str(lo)] = dict(
                    count=len(area),
                    hits=int(hit.sum()),
                    miss_no_foreground=int((missed & (peak < 0.5)).sum()),
                    miss_small_filter_only=int((missed & rescue.astype(bool)).sum()),
                )
            report[seed] = bins
            print(seed, bins, flush=True)
    illustrate([examples["miss"], examples["hit"]], root / "small-signal.png")
    (root / "small-signal.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
