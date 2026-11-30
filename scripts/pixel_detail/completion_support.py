"""Audit partial, visually anchored object masks against motion-derived targets."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from inventory_static.model import read, sha
from instance_discovery.detect import Detector, match
from motion_grouping.footprints import motion_target
from palette_transfer.components import masks
from pixel_detail.local_contrast import ContrastRefiner, contrast_channels
from pixel_detail.train import inputs


@torch.inference_mode()
def run(home, out, s):
    pix = read(Path("scripts/pixel_detail/lock.json"))
    fit = read(Path("scripts/pixel_detail/paint-lock.json"))
    prior = read(Path("scripts/small_piece/thin-lock.json"))
    enc = patch_encoder(home / "conservation-confirm/trace-input", s, prior, "cpu")
    det = Detector().eval()
    f = home / "tiny-piece/results" / f"plain{s}-small.pt"
    assert sha(f) == pix[f.name]
    det.load_state_dict(
        torch.load(f, map_location="cpu", weights_only=True)["detector"]
    )
    ck = torch.load(
        home / "local-detail/results" / f"plain{s}-rgb.pt",
        weights_only=True,
        map_location="cpu",
    )
    assert ck["mode"] == "rgb" and ck["seed"] == s and ck["paint_lock"] == fit
    h = ContrastRefiner().eval()
    h.load_state_dict(ck["refiner"])
    result = {}
    for split in ("pilot", "fit"):
        rows = []
        for m in sorted((home / "paint-motion" / split).glob("cell-*/manifest.json")):
            for r in read(m)["rows"]:
                with np.load(m.parent / f"{r['seed']}.npz") as z:
                    clips = [z[k] for k in ("low", "high")]
                    imgs = np.stack([c[0, 0] for c in clips])
                    base, _ = inputs(view(imgs, "gray"), z, enc, det, "cpu")
                    ch = contrast_channels(imgs, z, "cpu")
                    p = h(base, ch, "rgb").sigmoid()[:, 0].numpy()
                    keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                    for i, k in enumerate(("low", "high")):
                        target = motion_target(clips[i][-1])
                        fg = (p[i] >= 0.5) & keep
                        parts = masks(fg, True)
                        matched = match(parts, target[None])
                        n = int((fg & target).sum())
                        area = int(target.sum())
                        rows.append(
                            dict(
                                id=r["seed"],
                                paint=k,
                                target_area=area,
                                anchored=n > 0,
                                covers=n / area,
                                matched=bool(matched),
                                partial=bool(n and not matched),
                            )
                        )
        support = {
            k: len(
                {
                    v["id"]
                    for v in rows
                    if v["partial"] and (k == "either" or v["paint"] == k)
                }
            )
            for k in ("low", "high", "either")
        }
        result[split] = dict(
            layouts=len(rows) // 2,
            support=support,
            qualified=support["either"] >= (40 if split == "fit" else 5),
            rows=rows,
        )
        print(s, split, support, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    (out / f"seed-{s}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("home", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("s", type=int)
    run(**vars(p.parse_args()))
