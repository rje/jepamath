"""Change only the sensor detail supplied to the frozen supplemental branch."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, match
from inventory_material.exact import render_stocks
from inventory_static.model import read, sha
from jepatrain.data import downsample
from motion_grouping.analyze import describe
from palette_transfer.components import masks
from pixel_detail.focal_paint import PAINTS
from pixel_detail.local_contrast import ContrastRefiner, contrast_channels
from pixel_detail.small_proposals import add_regions
from pixel_detail.train import inputs
from small_piece.thin_start import start


def capture(source, out, count):
    rows = []
    for cell in range(4):
        folder = source / "geometry" / f"cell-{cell}"
        records = read(folder / "manifest.json")["rows"][:count]
        assert len(records) == count
        for row in records:
            sid = row["seed"]
            physical, _, _ = start(sid, cell, 6, row["near"])
            base, xy, big, thin = physical
            images = []
            for dims in (big, thin):
                parts = list(zip(xy, dims, strict=True))
                for paint in PAINTS:
                    images.append(
                        render_stocks(
                            base, 0.018, [parts], focal_color=paint, resolution=256
                        )[0][0]
                    )
            images.append(render_stocks(base, 0.018, [[]], resolution=256)[0][0])
            high = np.stack(images)
            assert high.shape == (5, 256, 256, 3)
            with np.load(source / "scenes" / folder.name / f"{sid}.npz") as z:
                low = np.concatenate(
                    (z["frames"][0, :, :2].reshape(4, 128, 128, 3), z["blanks"][:1])
                )
                assert np.array_equal(downsample(high, 128), low)
                np.savez_compressed(
                    out / f"{sid}.npz",
                    high=high,
                    low=low,
                    **{k: z[k] for k in ("box", "ring", "hopper", "objects")},
                )
            rows.append(sid)
    (out / "manifest.json").write_text(json.dumps(rows) + "\n")
    print("captured", len(rows), flush=True)


@torch.inference_mode()
def evaluate(home, out, s):
    pix = read(Path("scripts/pixel_detail/lock.json"))
    prior = read(Path("scripts/small_piece/thin-lock.json"))
    paint = read(Path("scripts/pixel_detail/paint-lock.json"))
    enc = patch_encoder(home / "conservation-confirm/trace-input", s, prior, "cpu")
    det = Detector().eval()
    f = home / "tiny-piece/results" / f"plain{s}-small.pt"
    assert sha(f) == pix[f.name]
    det.load_state_dict(
        torch.load(f, weights_only=True, map_location="cpu")["detector"]
    )
    heads = {}
    for k in ("neutral", "rgb"):
        ck = torch.load(
            home / "local-detail/results" / f"plain{s}-{k}.pt",
            weights_only=True,
            map_location="cpu",
        )
        assert ck["paint_lock"] == paint and ck["seed"] == s and ck["mode"] == k
        h = ContrastRefiner().eval()
        h.load_state_dict(ck["refiner"])
        heads[k] = h
    rec = {k: [] for k in ("ordinary", "upsampled", "native256")}
    ids = read(out / "manifest.json")
    for sid in ids:
        with np.load(out / f"{sid}.npz") as z:
            low = z["low"]
            base, _ = inputs(view(low, "gray"), z, enc, det, "cpu")
            ch = contrast_channels(low, z, "cpu")
            neutral = (
                heads["neutral"](base, ch, "neutral").sigmoid()[:, 0] >= 0.5
            ).numpy()
            probs = {"ordinary": heads["rgb"](base, ch, "rgb").sigmoid()[:, 0].numpy()}
            log256 = F.interpolate(
                base, scale_factor=2, mode="bilinear", align_corners=False
            )
            up = (
                F.interpolate(
                    torch.from_numpy(low.copy()).permute(0, 3, 1, 2).float(),
                    scale_factor=2,
                    mode="bilinear",
                    align_corners=False,
                )
                .round()
                .byte()
                .permute(0, 2, 3, 1)
                .numpy()
            )
            roi = {k: z[k].repeat(2, 0).repeat(2, 1) for k in ("ring", "hopper")}
            for k, im in (("upsampled", up), ("native256", z["high"])):
                aux = contrast_channels(im, roi, "cpu")
                big = heads["rgb"](log256, aux, "rgb").sigmoid()
                probs[k] = F.avg_pool2d(big, 2)[:, 0].numpy()
            keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
            for k, prob in probs.items():
                choices = []
                for i in range(5):
                    old = masks(neutral[i] & keep, True)
                    supp = masks((prob[i] >= 0.5) & keep, True)
                    full = add_regions(old, supp, 21)
                    if i == 4:
                        choices.append([0, int(len(full) == 0)])
                    else:
                        truth = z["objects"][i // 2]
                        choices.append(
                            [
                                match(full, truth[-1:]),
                                int(len(full) == 6 and match(full, truth) == 6),
                            ]
                        )
                rec[k].append(choices)
    np.savez_compressed(out / f"scores-{s}.npz", ids=ids, **rec)
    rng = np.random.default_rng(316580)
    n = len(ids) // 4
    d = np.concatenate(
        [rng.integers(c * n, (c + 1) * n, (10000, n)) for c in range(4)], axis=1
    )
    stats = {}
    for i, name in enumerate(
        ("large_orange", "large_green", "thin_orange", "thin_green", "blank")
    ):
        stats[name] = {}
        for j, metric in enumerate(("focal", "complete")):
            vals = {k: np.asarray(v)[:, i, j] for k, v in rec.items()}
            vals["gain_vs_upsampled"] = vals["native256"] - vals["upsampled"]
            vals["gain_vs_ordinary"] = vals["native256"] - vals["ordinary"]
            stats[name][metric] = {k: describe(a, d) for k, a in vals.items()}
    (out / f"summary-{s}.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n"
    )
    print(s, stats["thin_orange"]["focal"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--home", type=Path)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.seed is None:
        capture(a.source, a.out, a.count)
    else:
        evaluate(a.home, a.out, a.seed)
