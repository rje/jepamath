"""Add an isolated contrast proposal to neutral regions using a video-derived size cap."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, match
from inventory_static.model import read, sha
from motion_grouping.analyze import describe
from palette_transfer.components import masks
from pixel_detail.local_contrast import ContrastRefiner, contrast_channels
from pixel_detail.train import inputs


def add_regions(incumbent, alternative, limit):
    existing = incumbent.any(0)
    accepted = [p for p in alternative if p.sum() <= limit and not (p & existing).any()]
    if not accepted:
        return incumbent
    return np.concatenate((incumbent, np.stack(accepted)))


@torch.inference_mode()
def score(panel, home, out, s):
    weights = home / "conservation-confirm/trace-input"
    ckroot = home / "local-detail/results"
    prior = read(Path("scripts/small_piece/thin-lock.json"))
    pix = read(Path("scripts/pixel_detail/lock.json"))
    paint = read(Path("scripts/pixel_detail/paint-lock.json"))
    areas = [
        row[k]["focal_area"]
        for f in (home / "paint-motion/fit").glob("cell-*/manifest.json")
        for row in read(f)["rows"]
        for k in ("low", "high")
    ]
    assert len(areas) == 512
    limit = max(areas)
    files = [
        f.parent / f"{r['seed']}.npz"
        for f in sorted(panel.glob("cell-*/manifest.json"))
        for r in read(f)
    ]
    assert len(set(files)) == 128 and limit == 21
    enc = patch_encoder(weights, s, prior, "cpu")
    det = Detector().eval()
    f = home / "tiny-piece/results" / f"plain{s}-small.pt"
    assert sha(f) == pix[f.name]
    det.load_state_dict(
        torch.load(f, map_location="cpu", weights_only=True)["detector"]
    )
    heads = {}
    for k in ("neutral", "rgb"):
        ck = torch.load(
            ckroot / f"plain{s}-{k}.pt", weights_only=True, map_location="cpu"
        )
        assert ck["mode"] == k and ck["seed"] == s and ck["paint_lock"] == paint
        h = ContrastRefiner().eval()
        h.load_state_dict(ck["refiner"])
        heads[k] = h
    values = {
        k: []
        for k in ("neutral", "rgb", "any_addition", "small_addition", "center_addition")
    }
    for f in files:
        with np.load(f) as z:
            images = np.concatenate((z["frames"].reshape(-1, 128, 128, 3), z["blanks"]))
            keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
            truth = z["objects"]
            parent, _ = inputs(view(images, "gray"), z, enc, det, "cpu")
            ch = contrast_channels(images, z, "cpu")
            probabilities = {
                k: h(parent, ch, k).sigmoid().numpy() for k, h in heads.items()
            }
            maps = {k: (p[:, 0] >= 0.5) & keep for k, p in probabilities.items()}
            rec = {k: [] for k in values}
            for i, (n, r) in enumerate(zip(maps["neutral"], maps["rgb"], strict=True)):
                normal = masks(n, True)
                rgb = masks(r, True)
                centered = rgb[
                    np.array(
                        [probabilities["rgb"][i, 1][p].max() >= 0.5 for p in rgb],
                        dtype=bool,
                    )
                ]
                for key, v in (
                    ("center_addition", add_regions(normal, centered, limit)),
                    ("neutral", normal),
                    ("rgb", rgb),
                    ("any_addition", add_regions(normal, rgb, 16384)),
                    ("small_addition", add_regions(normal, rgb, limit)),
                ):
                    if i < 16:
                        tr = truth[(i // 4) % 2]
                        num = match(v, tr)
                        rec[key].append(
                            (
                                match(v, tr[-1:]),
                                int(num == 6 and len(v) == 6),
                                6 - num,
                                len(v) - num,
                            )
                        )
                    else:
                        rec[key].append((0, int(len(v) == 0), 0, len(v)))
            for k in values:
                values[k].append(rec[k])
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out / f"seed-{s}.npz", ids=[p.stem for p in files], **values)


def analyze(out, archive):
    rng = np.random.default_rng(303971)
    with np.load(out / "seed-0.npz") as initial:
        ids = initial["ids"]
    n = len(ids) // 4
    assert len(set(ids)) == len(ids) == 4 * n and n in (32, 64)
    draw = np.concatenate(
        [rng.integers(c * n, (c + 1) * n, (10000, n)) for c in range(4)], axis=1
    )
    summary = {}
    for s in (0, 1):
        with np.load(out / f"seed-{s}.npz") as z:
            assert np.array_equal(z["ids"], ids)
            if archive:
                with np.load(archive / f"choices-{s}.npz") as a:
                    assert np.array_equal(z["ids"], a["ids"])
                    for k in ("neutral", "rgb"):
                        assert np.array_equal(
                            z[k][:, :16, :2], a[k].reshape(128, 16, 2)
                        ) and np.array_equal(z[k][:, 16:, 1], a[k + "_blank"])
            systems = {}
            base = z["neutral"]
            for k in (
                "neutral",
                "rgb",
                "any_addition",
                "small_addition",
                "center_addition",
            ):
                v = z[k]
                m = {}
                for i in range(18):
                    name = (
                        f"{('original','changed')[i//8]}_{('large','thin')[(i//4)%2]}_{('orange','green','lavender','pink')[i%4]}"
                        if i < 16
                        else ("original_blank", "changed_blank")[i - 16]
                    )
                    m[name] = {
                        metric: describe(v[:, i, j], draw)
                        for j, metric in enumerate(
                            ("focal", "complete", "missed", "extra")
                        )
                    }
                    for j, metric in enumerate(("focal", "complete")):
                        m[name]["gain_" + metric] = describe(
                            v[:, i, j] - base[:, i, j], draw
                        )
                systems[k] = m
            a = systems["small_addition"]
            g = a["original_thin_orange"]["gain_focal"]
            retention = all(
                a[t + "_" + key][metric][1] > -0.05
                for t in ("original", "changed")
                for key, metric in (
                    ("large_orange", "gain_complete"),
                    ("large_green", "gain_complete"),
                    ("thin_green", "gain_focal"),
                    ("blank", "gain_complete"),
                )
            )
            absolute = all(
                a[t + "_thin_" + p]["complete"][1] > 0.75
                for t in ("original", "changed")
                for p in ("orange", "green", "lavender", "pink")
            )
            summary[s] = dict(
                systems=systems,
                primary=g[0] >= 0.10 and g[1] > 0,
                retention=retention,
                absolute=absolute,
            )
            a = systems["center_addition"]
            effect = a["original_thin_orange"]["gain_focal"]
            summary[s]["center_gate"] = dict(
                primary=effect[0] >= 0.10 and effect[1] > 0,
                retention=all(
                    a[t + "_" + key][metric][1] > -0.05
                    for t in ("original", "changed")
                    for key, metric in (
                        ("large_orange", "gain_complete"),
                        ("large_green", "gain_complete"),
                        ("thin_green", "gain_focal"),
                        ("blank", "gain_complete"),
                    )
                ),
                absolute=all(
                    a[t + "_thin_" + p]["complete"][1] > 0.75
                    for t in ("original", "changed")
                    for p in ("orange", "green", "lavender", "pink")
                ),
            )
            print(s, g, retention, absolute, flush=True)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--panel", type=Path)
    p.add_argument("--home", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--archive", type=Path)
    a = p.parse_args()
    if a.seed is None:
        analyze(a.out, a.archive)
    else:
        score(a.panel, a.home, a.out, a.seed)
