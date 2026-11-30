"""Repaint the single focal piece, preserving physical layout and verifying removal masks."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import binary_dilation
from appearance.frames import luma, view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, match
from inventory_material.exact import render_stocks
from inventory_static.model import read, sha
from motion_grouping.analyze import describe
from motion_grouping.footprints import difference
from palette_transfer.components import masks
from pixel_detail.train import Refiner, inputs
from small_piece.thin_start import start

PAINTS = ((0.95, 0.54, 0.12, 1.0), (0.26, 0.90, 0.55, 1.0))


def render(source, out, cell):
    folder = source / f"cell-{cell}"
    dest = out / folder.name
    dest.mkdir(exist_ok=True, parents=True)
    rows = read(folder / "manifest.json")["rows"]
    assert len(rows) == 32
    for r in rows:
        sid = r["seed"]
        physical, _, _ = start(sid, cell, 6, r["near"])
        base, centers, big, thin = physical
        films = []
        truth = []
        levels = []
        with np.load(folder / f"{sid}.npz") as z:
            for size, dims in enumerate((big, thin)):
                parts = list(zip(centers, dims, strict=True))
                without = render_stocks(base, 0.018, [parts[:-1]])[0][0]
                images = []
                refs = []
                ids = []
                for paint in PAINTS:
                    im, seg = render_stocks(base, 0.018, [parts], focal_color=paint)
                    images.append(im[0])
                    refs.append(difference(im[0], without))
                    ids.append(seg[0])
                original = sid % 2
                assert np.array_equal(ids[0], ids[1])
                assert np.array_equal(images[original], z["images"][size])
                assert np.array_equal(refs[original], z["ref"][size])
                union = refs[0] | refs[1]
                assert min(ref.sum() for ref in refs) > 0
                # Antialiased edge pixels can differ between paints even if both
                # stay within ten brightness levels of the empty reference.
                stride = ids[0].shape[0] // 128
                footprint = (ids[0] == 6).reshape(128, stride, 128, stride).any((1, 3))
                support = binary_dilation(footprint, structure=np.ones((3, 3)))
                assert not (np.any(images[0] != images[1], axis=-1) & ~support).any()
                contrasts = [
                    float(abs(luma(im).astype(float) - luma(without))[union].mean())
                    for im in images
                ]
                films.append(images)
                truth.append(refs)
                levels.append(contrasts)
            np.savez_compressed(
                dest / f"{sid}.npz",
                images=films,
                ref=truth,
                contrast=levels,
                **{k: z[k] for k in ("box", "hopper", "ring")},
            )
    (dest / "manifest.json").write_text(json.dumps([r["seed"] for r in rows]))
    print(cell, len(rows), flush=True)


@torch.inference_mode()
def score(panel, weights, parents, refiners, mode):
    lock = read(Path("scripts/pixel_detail/lock.json"))
    prior = read(Path("scripts/small_piece/thin-lock.json"))
    paths = [
        f.parent / f"{sid}.npz"
        for f in sorted(panel.glob("cell-*/manifest.json"))
        for sid in read(f)
    ]
    assert len(set(paths)) == 128
    draws = np.concatenate(
        [
            np.random.default_rng(294980 + c).integers(
                c * 32, (c + 1) * 32, (10000, 32)
            )
            for c in range(4)
        ],
        axis=1,
    )
    report = {}
    for s in (0, 1):
        enc = patch_encoder(weights, s, prior, "cpu")
        det = Detector().eval()
        f = parents / f"plain{s}-small.pt"
        assert sha(f) == lock[f.name]
        det.load_state_dict(
            torch.load(f, map_location="cpu", weights_only=True)["detector"]
        )
        ck = torch.load(
            refiners / f"plain{s}-{mode}.pt", map_location="cpu", weights_only=True
        )
        assert ck["seed"] == s and ck["mode"] == mode and ck["lock"] == lock
        h = Refiner().eval()
        h.load_state_dict(ck["refiner"])
        records = []
        levels = []
        ious = []
        for path in paths:
            with np.load(path) as z:
                base, img = inputs(
                    view(z["images"].reshape(4, 128, 128, 3), "gray"),
                    z,
                    enc,
                    det,
                    "cpu",
                )
                prob = h(base, img).sigmoid()[:, 0].numpy().reshape(2, 2, 128, 128)
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                ref = z["ref"]
                rec = np.zeros((2, 2, 3))
                union = ref.any(1)
                for i in (0, 1):
                    for j in (0, 1):
                        pred = masks((prob[i, j] >= 0.5) & keep, True)
                        rec[i, j] = [
                            match(pred, ref[i, j : j + 1]),
                            match(pred, union[i : i + 1]),
                            prob[i, j][union[i]].mean(),
                        ]
                records.append(rec)
                levels.append(z["contrast"])
                ious.append(ref.all(1).sum((1, 2)) / union.sum((1, 2)))
        a = np.asarray(records)
        contrast = np.asarray(levels)
        report[s] = {}
        for i, size in enumerate(("large", "thin")):
            d = contrast[:, i, 1] - contrast[:, i, 0]
            sign = np.sign(d)
            effect = sign[:, None] * (a[:, i, 1] - a[:, i, 0])
            info = {}
            for j, k in enumerate(("own", "union", "probability")):
                mid = a[:, i, :, j].mean(1)
                info[k] = dict(
                    higher=describe(mid + effect[:, j] / 2, draws),
                    lower=describe(mid - effect[:, j] / 2, draws),
                    gain=describe(effect[:, j], draws),
                )
            report[s][size] = dict(
                metrics=info,
                green_higher=int((d > 0).sum()),
                ties=int((d == 0).sum()),
                contrast_gap=describe(abs(d), draws),
                mask_iou=describe(np.asarray(ious)[:, i], draws),
            )
        print(s, report[s]["thin"]["metrics"]["own"], flush=True)
    (panel / f"scores-{mode}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    subs = p.add_subparsers(dest="cmd", required=True)
    r = subs.add_parser("render")
    for n in ("source", "out"):
        r.add_argument(n, type=Path)
    r.add_argument("cell", type=int)
    s = subs.add_parser("score")
    for n in ("panel", "weights", "parents", "refiners"):
        s.add_argument(n, type=Path)
    s.add_argument("mode", choices=("native", "object"))
    args = vars(p.parse_args())
    cmd = args.pop("cmd")
    (render if cmd == "render" else score)(**args)
