"""Screen fresh camera layouts for rare region proposals, verifying labels by movement."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from geometry_lesson.render import place
from instance_discovery.detect import Detector
from inventory_material.exact import render_stocks, scene
from inventory_static.render import Reject, box_tokens, hopper_px
from inventory_static.model import read, sha
from motion_grouping.render import path, render_paths
from motion_grouping.footprints import motion_target
from palette_transfer.components import masks
from palette_transfer.render import settings
from pixel_detail.local_contrast import ContrastRefiner, contrast_channels
from pixel_detail.proposal_evidence import FEATURES, proposals
from pixel_detail.train import inputs


@torch.inference_mode()
def run(home, out, cell, base_seed, draws):
    lock = read(Path("scripts/small_piece/thin-lock.json"))
    pix = read(Path("scripts/pixel_detail/lock.json"))
    paint = read(Path("scripts/pixel_detail/paint-lock.json"))
    nets = []
    for s in (0, 1):
        enc = patch_encoder(home / "conservation-confirm/trace-input", s, lock, "cpu")
        det = Detector().eval()
        f = home / "tiny-piece/results" / f"plain{s}-small.pt"
        assert sha(f) == pix[f.name]
        det.load_state_dict(
            torch.load(f, map_location="cpu", weights_only=True)["detector"]
        )
        heads = {}
        for k in ("neutral", "rgb"):
            chk = torch.load(
                home / "local-detail/results" / f"plain{s}-{k}.pt",
                weights_only=True,
                map_location="cpu",
            )
            assert chk["mode"] == k and chk["seed"] == s and chk["paint_lock"] == paint
            h = ContrastRefiner().eval()
            h.load_state_dict(chk["refiner"])
            heads[k] = h
        nets.append((enc, det, heads))
    dest = out / f"cell-{cell}"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    rejected = Counter()
    eligible = flagged = 0
    for i in range(draws):
        sid = base_seed + cell * 10000 + i
        rng = np.random.default_rng([sid, 305119])
        n = 2 + i % 4
        kind = ("box", "cylinder")[(i // 4) % 2]
        try:
            base = scene(sid, cell)
            base = settings(base, sid)[(i // 8) % 4]
            dimension = rng.uniform(0.012, 0.027, n)
            ratio = np.exp(rng.uniform(-1.45, 1.45, n)) if kind == "box" else np.ones(n)
            dims = np.c_[dimension * np.sqrt(ratio), dimension / np.sqrt(ratio)]
            xy = place(rng, dims, np.asarray(base.scene.box.inner_size) / 2)
            parts = list(zip(xy, dims, strict=True))
            imgs, _ = render_stocks(base, 0.018, [[], parts], kind)
            hopper, ring = hopper_px(base, 128, 8)
            info = dict(box=box_tokens(base), hopper=hopper, ring=ring)
            keep = info["box"].repeat(8, 0).repeat(8, 1) & ~hopper
            im = imgs[1:2]
            ch = contrast_channels(im, info, "cpu")
            gray = view(im, "gray")
            preds = []
            for enc, det, heads in nets:
                par, _ = inputs(gray, info, enc, det, "cpu")
                maps = {k: h(par, ch, k).sigmoid()[0].numpy() for k, h in heads.items()}
                nn, rr = [
                    masks((maps[k][0] >= 0.5) & keep, True) for k in ("neutral", "rgb")
                ]
                preds.append((nn, rr, maps))
            eligible += 1
            if not any(
                any(p.sum() <= 21 and not (p & normal.any(0)).any() for p in alt)
                for normal, alt, _ in preds
            ):
                continue
            flagged += 1
            routes = [
                path(rng, xy, dims, j, np.asarray(base.scene.box.inner_size) / 2)
                for j in range(n)
            ]
            film, meta = render_paths(base, sid, xy, dims, routes, kind)
            assert (
                np.array_equal(film["clips"][0, 0], im[0])
                and min(m["iou"] for m in meta["measures"]) >= 0.95
            )
            truth = np.stack([motion_target(c) for c in film["clips"]])
            recs = []
            for normal, alt, maps in preds:
                recs.append(
                    [
                        dict(features=list(map(float, f)), target=b, iou=float(v))
                        for f, b, v in proposals(
                            normal,
                            alt,
                            maps["neutral"],
                            maps["rgb"],
                            ch[0].numpy(),
                            truth,
                        )
                    ]
                )
            rows.append(
                dict(
                    seed=sid, features=recs, quantity=n, shape=kind, scheme=(i // 8) % 4
                )
            )
            np.savez_compressed(dest / f"{sid}.npz", clips=film["clips"], **info)
        except Reject as e:
            rejected[str(e)] += 1
    rec = dict(
        scanned=draws,
        eligible=eligible,
        flagged=flagged,
        verified=len(rows),
        rows=rows,
        rejected=rejected,
        feature_names=FEATURES,
    )
    (dest / "manifest.json").write_text(json.dumps(rec, allow_nan=False))
    print(
        cell,
        draws,
        eligible,
        flagged,
        len(rows),
        [
            [
                sum(any(f["target"] == y for f in r["features"][s]) for r in rows)
                for y in (True, False)
            ]
            for s in (0, 1)
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("home", "out"):
        p.add_argument(k, type=Path)
    for k in ("cell", "base_seed", "draws"):
        p.add_argument(k, type=int)
    run(**vars(p.parse_args()))
