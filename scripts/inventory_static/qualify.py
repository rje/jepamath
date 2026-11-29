"""Measure the sixteen predeclared shortcuts on the exact images before GPU evaluation."""

import argparse, hashlib, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial.distance import cdist
from scipy.ndimage import label
from PIL import Image, ImageDraw
from site_choice_score import wins
from visible_factorial_balance import balance
from visible_factorial_controls import describe
from inventory_static.layout import indices, contrasts

RULES = (
    "rgb_area",
    "rgb_perimeter",
    "rgb_span",
    "rgb_second_aspect",
    "rgb_second_over_largest",
    "rgb_area_over_largest",
    "physical_area",
    "physical_perimeter",
    "physical_maximum",
    "physical_second_over_largest",
    "physical_area_over_largest",
    "center_span",
    "rgb_smallest_over_remainder",
    "physical_smallest_over_remainder",
    "pixels",
    "silhouette",
)


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(root):
    return [
        (root / f"cell-{c}" / f"{r['seed']}.npz", r)
        for c in range(4)
        for r in read(root / f"cell-{c}/manifest.json")["rows"]
    ]


def one(row):
    p, r = row
    keys, b, q = indices()
    with np.load(p) as z:
        frames = z["frames"]
        empty = z["empty"]
        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
        meta = [
            describe(im, empty, keep, info)
            for im, info in zip(frames, r["meta"], strict=True)
        ]
        assert all(
            a["rgb_components"] == 3 + k[0] for a, k in zip(meta, keys, strict=True)
        )
        mask = (abs(frames.astype(np.int16) - empty).max(-1) > 10) & keep
        for a, m, info in zip(meta, mask, r["meta"], strict=True):
            cc, num = label(m, np.ones((3, 3)))
            area = np.bincount(cc.ravel())[1:]
            area = np.sort(area[area >= 3])
            physical = np.sort(np.square(info["radii_m"]))
            a["rgb_smallest_over_remainder"] = area[0] / area[:-1].sum()
            a["physical_smallest_over_remainder"] = physical[0] / physical[:-1].sum()
        mask = mask[:, mask.any(0)]
        union = mask.astype(np.float32)
        shared = union @ union[b.ravel()].T
        silhouette = 1 - shared / (
            mask.sum(1)[:, None] + mask[b.ravel()].sum(1)[None, :] - shared
        )
        select = (frames != empty).any((0, 3)) & keep
        pixels = frames[:, select].reshape(len(frames), -1)
        pixdist = cdist(pixels, pixels[b.ravel()], metric="cityblock")
        result = []
        for name in RULES:
            if name == "pixels":
                d = pixdist
            elif name == "silhouette":
                d = silhouette
            else:
                v = np.array([a[name] for a in meta])
                d = abs(v[:, None] - v[b.ravel()][None])
            distances = d.reshape(len(keys), 2, 4, 4).mean(-1)
            margin = contrasts(distances[q])
            hits = wins(margin * np.array([1, -1])[None, :, None, None, None])
            result.append(hits.reshape(4, 2, 64))
    return np.stack(result), sha(p)


def sheet(p, r, out):
    _, b, q = indices()
    w = 156
    with np.load(p) as z:
        sheet = Image.new("RGB", (6 * w, 2 * (w + 37) + 27), "#f8f6f0")
        draw = ImageDraw.Draw(sheet)
        for j, label in enumerate(
            (
                "A  Reference",
                "B  Move",
                "C  Replace",
                "D  Both",
                "Three bank",
                "Four bank",
            )
        ):
            draw.text((j * w + 8, 5), label, fill="black")
        for c in range(2):
            y = 27 + c * (w + 37)
            for j, idx in enumerate([*q[:, c, 0, 0], b[0, 0, 0], b[1, 0, 0]]):
                im = z["frames"][idx].copy()
                im[z["hopper"]] = np.median(z["empty"][z["ring"]], 0)
                sheet.paste(
                    Image.fromarray(im).resize((w, w), Image.Resampling.NEAREST),
                    (j * w, y),
                )
            draw.text((8, y + w + 4), f"True inventory: {c+3} cylinders", fill="black")
    sheet.save(out)


def run(root, split):
    items = rows(root / split)
    expected = 32 if split == "dev" else 256
    assert len(items) == expected and len({r["seed"] for _, r in items}) == expected
    with ProcessPoolExecutor(6) as pool:
        got = list(pool.map(one, items, chunksize=2))
    x = np.stack(
        [v[0] for v in got], axis=1
    )  # rule, layout, condition, class, contrast
    boot = np.random.default_rng(124491).integers(expected, size=(10000, expected))
    report = {}
    weights = []
    passed = True
    for cls in range(2):
        d = x[:, :, 3, cls]
        raw = d.mean((1, 2))
        v = {"uniform_D": dict(zip(RULES, raw.tolist()))}
        try:
            w, _ = balance(d)
            eff = float(np.mean(1 / (w * w).sum(1)))
            weighted = (x[:, :, :, cls] * w[None, :, None, :]).sum(-1)
            means = weighted.mean(1)
            ci = np.quantile(
                weighted[:, :, 3][:, boot].mean(-1), [0.025, 0.975], axis=1
            )
            coverage = int(((d[0] == 0) * w).sum(-1).astype(bool).sum())
            v.update(
                effective=eff,
                area_opposed_layouts=coverage,
                valid=bool(
                    eff >= 16
                    and coverage >= expected / 4
                    and (split == "dev" or ((ci[0] > 0.4) & (ci[1] < 0.6)).all())
                ),
                cells={
                    k: dict(zip(RULES, means[:, i].tolist()))
                    for i, k in enumerate("ABCD")
                },
                D_bounds={k: ci[:, i].tolist() for i, k in enumerate(RULES)},
            )
            weights.append(w)
        except ValueError as e:
            # Exact scalar floor/ceiling under quarter-per-query and weight cap.
            sort = np.sort(d.reshape(len(RULES), expected, 4, 16), axis=-1)
            v.update(
                valid=False,
                reason=str(e),
                reachable={
                    k: [
                        float(sort[i, :, :, :4].mean()),
                        float(sort[i, :, :, -4:].mean()),
                    ]
                    for i, k in enumerate(RULES)
                },
            )
        passed = passed and v["valid"]
        report[str(cls + 3)] = v
    dest = root / f"{split}-qualification.json"
    audit = dict(
        layouts=expected,
        displays=len(indices()[0]) * expected,
        valid=passed,
        classes=report,
        min_core=min(r["min_core"] for _, r in items),
        min_move=min(r["min_move"] for _, r in items),
        min_stock_l1_m=min(r["min_stock_l1_m"] for _, r in items),
        hashes={p.name: h for (p, _), (_, h) in zip(items, got)},
        rejects=[
            read(root / split / f"cell-{c}/manifest.json")["rejected"] for c in range(4)
        ],
    )
    if len(weights) == 2:
        w = np.stack(weights, axis=1)
        np.savez_compressed(
            root / f"{split}-controls.npz",
            weights=w,
            hits=x.astype(np.float16),
            seeds=[r["seed"] for _, r in items],
        )
        scores = np.mean(
            [[report[cls]["cells"]["D"][k] for k in RULES] for cls in ("3", "4")],
            axis=0,
        )
        audit["winner"] = (
            RULES[int(np.argmax(np.round(scores, 12)))]
            if split == "dev"
            else read(root / "dev-qualification.json")["winner"]
        )
    dest.write_text(json.dumps(audit, indent=2))
    if split == "dev":
        sheet(*items[0], root / "contact.png")
    print(
        split,
        passed,
        [
            (c, r.get("effective"), r.get("area_opposed_layouts"))
            for c, r in report.items()
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("split")
    a = p.parse_args()
    run(a.root, a.split)
