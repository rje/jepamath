"""Identify merged or missed projected objects in the development RGB reader and show each failed RGB scene."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label
import jepamath_engine
from jepatrain.data import downsample
from jepagen.backends.rust_backend import RustBackend
from jepagen.sampler import Template, load_yaml
from jepagen.limiter import RenderLimiter
import visible_number_items as generator


def labels(image, background, keep):
    diff = (np.abs(image.astype("int16") - background).max(-1) > 10) & keep
    components, n = label(diff, np.ones((3, 3), bool))
    counts = np.bincount(components.ravel(), minlength=n + 1)
    return np.where((components > 0) & (counts[components] >= 3), components, 0)


def fingerprint(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def geometry(ep, limiter, rgb, keep, parts):
    sim = RustBackend(ep, limiter)
    for t in (0.75, 1.0, 1.25, 1.5):
        sim.step_to(t)
    limiter.acquire()
    raw, seg = jepamath_engine.render_batch([sim.eng])
    if not np.array_equal(downsample(raw, 128)[0], rgb):
        raise ValueError("Projection replay differs from archived RGB")
    seg = seg[0]
    stride = seg.shape[0] // 128
    core = seg[::stride, ::stride]
    info = []
    supports = []
    for o in ep.objects:
        mask = (core == o.id + 1) & keep
        footprint = (seg == o.id + 1).reshape(128, stride, 128, stride).any(
            (1, 3)
        ) & keep
        supports.append(footprint)
        vals, counts = np.unique(parts[mask], return_counts=True)
        intersection = {int(v): int(c) for v, c in zip(vals, counts, strict=True) if v}
        info.append(
            dict(
                object_id=o.id,
                core_pixels=int(mask.sum()),
                support_pixels=int(footprint.sum()),
                rgb_component_to_core_pixel_count=intersection,
                core_foreground_pixels=sum(intersection.values()),
            )
        )
    return info, supports


def analyze(source, output):
    work = []
    counts = defaultdict(Counter)
    draws = Counter()
    for m in sorted(source.glob("cell-*/manifest.json")):
        for row in json.loads(m.read_text())["rows"]:
            seed = row["seed"]
            cell = row["cell"]
            p = source / row["file"]
            assert hashlib.sha256(p.read_bytes()).hexdigest() == row["sha256"]
            with np.load(p) as z:
                images = z["images"]
                empty = z["empty"][-1]
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                for j in range(2):
                    for i, frames in enumerate(images[j]):
                        v = row["observations"][10 * j + i]
                        part = labels(frames[-1], empty, keep)
                        n = len(np.unique(part)) - 1
                        if n != v["rgb_components"]:
                            raise ValueError("Reader replay")
                        ok = n == v["count"]
                        for key, value in [
                            ("count", v["count"]),
                            ("count-and-role", (v["count"], v["source"])),
                            ("color", ("orange", "green")[seed % 2]),
                            ("cell", cell),
                            ("scale", "small" if v["length_m"] < 0.09 else "large"),
                            ("family", v["family"]),
                        ]:
                            counts[key][
                                (str(value), "correct" if ok else "missed")
                            ] += 1
                        draws["correct" if ok else "missed"] += 1
                        if not ok:
                            work.append(
                                dict(
                                    seed=seed,
                                    cell=cell,
                                    stage=v["source"],
                                    lower=j + 2,
                                    view=i,
                                    truth=v["count"],
                                    reader=n,
                                    rec=v,
                                    frames=frames.copy(),
                                    empty=empty.copy(),
                                    parts=part,
                                    keep=keep.copy(),
                                )
                            )
    limiter = RenderLimiter(str(source / ".limiter"), 60)
    base = load_yaml("configs/v4b_small.yaml", Template)
    capture = generator.capture
    for seed in sorted({x["seed"] for x in work}):
        subset = [x for x in work if x["seed"] == seed]
        targets = {fingerprint(x["frames"]): x for x in subset}
        cell = subset[0]["cell"]

        def observe(ep, lim, box, clear_mask=None):
            movie = capture(ep, lim, box, clear_mask)
            key = fingerprint(movie)
            if key in targets:
                w = targets.pop(key)
                w["objects"], w["supports"] = geometry(
                    ep, lim, w["frames"][-1], w["keep"], w["parts"]
                )
            return movie

        generator.capture = observe
        t = base.model_copy(
            update={
                "scene": base.scene.model_copy(
                    update={"hopper_sides": (("left", "right")[cell % 2],)}
                )
            }
        )
        try:
            generator.render_layout(seed, cell, t, limiter, clear=True)
        finally:
            generator.capture = capture
        if targets:
            raise ValueError(
                "Failed to locate specific development image in exact rerender"
            )
    fig, axes = plt.subplots(
        len(work), 3, squeeze=False, figsize=(11, 3.6 * len(work)), layout="constrained"
    )
    records = []
    for ax, w in zip(axes, work, strict=True):
        objects = w["objects"]
        parts = w["parts"]
        supports = w["supports"]
        rgb = w["frames"][-1]
        majority = [
            (
                max(
                    o["rgb_component_to_core_pixel_count"],
                    key=o["rgb_component_to_core_pixel_count"].get,
                )
                if o["rgb_component_to_core_pixel_count"]
                else None
            )
            for o in objects
        ]
        overlaps = defaultdict(list)
        for o, c in zip(objects, majority, strict=True):
            overlaps[c].append(o["object_id"])
        merged = [obj for k, obj in overlaps.items() if k is not None and len(obj) > 1]
        missed = [
            o["object_id"] for o, c in zip(objects, majority, strict=True) if c is None
        ]
        y, x = np.where(np.logical_or.reduce(supports))
        x0, x1 = max(0, x.min() - 7), min(128, x.max() + 8)
        y0, y1 = max(0, y.min() - 7), min(128, y.max() + 8)
        crop = np.s_[y0:y1, x0:x1]
        ax[0].imshow(rgb, interpolation="nearest")
        ax[0].add_patch(
            plt.Rectangle(
                (x0 - 0.5, y0 - 0.5),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor="white",
                linewidth=1,
            )
        )
        ax[0].set_title(
            f"{w['seed']} · {w['stage']} · {w['truth']} objects", fontsize=11
        )
        ax[1].imshow(rgb[crop], interpolation="nearest")
        ax[1].set_title("Archived RGB crop", fontsize=11)
        color = np.zeros((*parts.shape, 3), float)
        for n, k in enumerate(np.unique(parts[parts > 0])):
            color[parts == k] = plt.get_cmap("tab10")(n)[:3]
        ax[2].imshow(color[crop], interpolation="nearest")
        for idx, s in enumerate(supports):
            yc, xc = np.where(s)
            ax[2].contour(s[crop], levels=[0.5], colors=["white"], linewidths=0.6)
            ax[2].text(
                float(xc.mean() - x0),
                float(yc.mean() - y0),
                str(idx + 1),
                size=8,
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
                bbox=dict(facecolor="black", alpha=0.55, pad=1, edgecolor="none"),
            )
        ax[2].set_title(f"{w['reader']} RGB components · object outlines", fontsize=11)
        for a in ax:
            a.set_axis_off()
        records.append(
            {
                k: w[k]
                for k in [
                    "seed",
                    "cell",
                    "stage",
                    "lower",
                    "view",
                    "truth",
                    "reader",
                    "rec",
                    "objects",
                ]
            }
            | dict(
                objects_sharing_component=merged,
                objects_without_core_signal=missed,
                retained_RGB_component_sizes=sorted(
                    [int((parts == k).sum()) for k in np.unique(parts) if k],
                    reverse=True,
                ),
            )
        )
    fig.suptitle(
        "Development failures in the fixed visible-inventory reader",
        fontweight="semibold",
        fontsize=15,
    )
    fig.savefig(output / "development-error-contact.png", dpi=160, facecolor="white")
    plt.close(fig)
    split = {}
    for key, h in counts.items():
        split[key] = {
            v: {"correct": h[(v, "correct")], "missed": h[(v, "missed")]}
            for v in sorted({v for v, _ in h})
        }
    (output / "development-error-mechanisms.json").write_text(
        json.dumps(dict(totals=draws, groups=split, errors=records), indent=1) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    analyze(a.source, a.output)
