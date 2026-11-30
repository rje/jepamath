"""Explain residual losses on the confirmed 256-layout thin orange panel."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import label
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, match
from inventory_static.model import read, sha
from palette_transfer.components import masks, CONNECT
from pixel_detail.local_contrast import ContrastRefiner, contrast_channels
from pixel_detail.small_proposals import add_regions
from pixel_detail.train import inputs


def trace(home, s):
    target = home / "proposal-confirmation"
    out = home / "residual-thin"
    out.mkdir(exist_ok=True)
    pix = read(Path("scripts/pixel_detail/lock.json"))
    prior = read(Path("scripts/small_piece/thin-lock.json"))
    paint = read(Path("scripts/pixel_detail/paint-lock.json"))
    enc = patch_encoder(home / "conservation-confirm/trace-input", s, prior, "cpu")
    det = Detector().eval()
    f = home / "tiny-piece/results" / f"plain{s}-small.pt"
    assert sha(f) == pix[f.name]
    det.load_state_dict(
        torch.load(f, map_location="cpu", weights_only=True)["detector"]
    )
    heads = {}
    for k in ("neutral", "rgb"):
        ck = torch.load(
            home / "local-detail/results" / f"plain{s}-{k}.pt",
            map_location="cpu",
            weights_only=True,
        )
        assert ck["seed"] == s and ck["mode"] == k and ck["paint_lock"] == paint
        h = ContrastRefiner().eval()
        h.load_state_dict(ck["refiner"])
        heads[k] = h
    with np.load(target / f"seed-{s}.npz") as z:
        recorded = dict(zip(z["ids"], z["small_addition"][:, 4, 0], strict=True))
    rows = []
    with torch.inference_mode():
        for stream in ("306", "307"):
            for f in sorted((target / stream / "scenes").glob("cell-*/manifest.json")):
                for row in read(f):
                    sid = row["seed"]
                    with np.load(f.parent / f"{sid}.npz") as z:
                        im = z["frames"][0, 1, 0][None]
                        truth = z["objects"][1, -1]
                        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                        par, _ = inputs(view(im, "gray"), z, enc, det, "cpu")
                        ch = contrast_channels(im, z, "cpu")
                        b, c = [
                            h(par, ch, k).sigmoid()[0, 0].numpy()
                            for k, h in heads.items()
                        ]
                        normal = masks((b >= 0.5) & keep, True)
                        fg = (c >= 0.5) & keep
                        color = masks(fg, True)
                        full = add_regions(normal, color, 21)
                        hit = match(full, truth[None])
                        assert recorded[str(sid)] == hit
                        if hit:
                            reason = "recovered"
                        elif match(color, truth[None]):
                            matching = [p for p in color if match(p[None], truth[None])]
                            reason = (
                                "overlap_veto"
                                if any(p.sum() <= 21 for p in matching)
                                else "size_veto"
                            )
                        elif not (fg & truth).any():
                            reason = "no_above_threshold_pixel"
                        else:
                            cc, _ = label(fg, CONNECT)
                            ids = np.unique(cc[truth])
                            components = [cc == j for j in ids if j]
                            reason = (
                                "matching_component_below_minimum"
                                if any(
                                    p.sum() < 8 and match(p[None], truth[None])
                                    for p in components
                                )
                                else "insufficient_mask_overlap"
                            )
                        rows.append(
                            dict(
                                seed=sid,
                                reason=reason,
                                area=int(truth.sum()),
                                contrast=float(row["contrast"][0][1][0]),
                                center_x=float(np.nonzero(truth)[1].mean()),
                                center_y=float(np.nonzero(truth)[0].mean()),
                                above_on_piece=int((fg & truth).sum()),
                                peak=float(c[truth].max()),
                                mean=float(c[truth].mean()),
                            )
                        )
    assert len(rows) == len(recorded) == 256
    categories = Counter(r["reason"] for r in rows)
    (out / f"seed-{s}.json").write_text(
        json.dumps(dict(counts=categories, rows=rows), indent=2) + "\n"
    )
    print(s, categories, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("home", type=Path)
    p.add_argument("s", type=int)
    trace(**vars(p.parse_args()))
