"""Match four continuous movies on layout and endpoint images while changing their pairing."""

import argparse, json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.ndimage import label
from center_lesson.render import paths
from inventory_static.render import (
    scene,
    box_tokens,
    hopper_px,
    episode,
    RustBackend,
    jepamath_engine,
    downsample,
    Reject,
)


def profiles(rng, n):
    total = rng.uniform(0.043, 0.057) ** 2
    order = rng.permutation(n)
    weights = rng.uniform(0.8, 1.2, n - 1)
    weights /= weights.sum()
    out = []
    for high in (rng.uniform(0.68, 0.74), rng.uniform(0.505, 0.53)):
        share = np.r_[high, (1 - high) * weights][order]
        out.append(np.sqrt(total * share))
    return np.array(out)


def build(seed, cell, offset, sample=False):
    base = scene(seed, cell)
    origin = np.array(base.scene.box.center)
    inner = np.array(base.scene.box.inner_size) / 2
    box = box_tokens(base)
    hopper, ring = hopper_px(base, 128, 8)
    keep = box.repeat(8, 0).repeat(8, 1) & ~hopper

    def eng(xy, rr):
        sim = RustBackend(
            episode(
                base, "redistribution", [(origin + p, r, "box") for p, r in zip(xy, rr)]
            ),
            None,
        )
        sim.step_to(0.75)
        return sim.eng

    empty = downsample(jepamath_engine.render_batch([eng([], [])])[0], 128)[0]
    ends = []
    audit = []
    examples = None
    for stock in range(8):
        n = 3 + offset + stock // 4
        rng = np.random.default_rng([seed, stock, 232])
        pairs = np.triu_indices(n, 1)
        t = np.linspace(0, 1, 17)[:, None]
        for attempt in range(160):
            (_, xy), _ = paths(rng, n, inner)
            a, b = profiles(rng, n), profiles(rng, n)
            envelope = (1 - t) * a.max(0) + t * b.max(0)
            sep = np.linalg.norm(xy[:, pairs[0]] - xy[:, pairs[1]], axis=-1)
            if (abs(xy) + envelope[..., None] + 0.003 >= inner).any() or (
                sep < envelope[:, pairs[0]] + envelope[:, pairs[1]] + 0.008
            ).any():
                continue
            frames = {}
            smallest = 10000
            for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
                radii = (1 - t) * a[i] + t * b[j]
                radii[0] = a[i]
                radii[-1] = b[j]
                rgb, seg = jepamath_engine.render_batch(
                    [eng(p, rr) for p, rr in zip(xy, radii)]
                )
                rgb = downsample(rgb, 128)
                stride = seg.shape[1] // 128
                for im, ids in zip(rgb, seg[:, ::stride, ::stride]):
                    mask = (abs(im.astype(np.int16) - empty).max(-1) > 10) & keep
                    cc, k = label(mask, np.ones((3, 3)))
                    areas = np.bincount(cc.ravel())[1:]
                    core = np.bincount(ids[keep].astype(int), minlength=n + 1)[
                        1 : n + 1
                    ]
                    if len(core) != n or core.min() < 8 or (areas >= 3).sum() != n:
                        break
                    smallest = min(smallest, int(core.min()))
                else:
                    frames[i, j] = rgb
                    continue
                break
            if len(frames) == 4:
                break
        else:
            raise Reject("unreadable redistribution path")
        for i in (0, 1):
            assert np.array_equal(frames[i, 0][0], frames[i, 1][0])
            assert np.array_equal(frames[0, i][-1], frames[1, i][-1])
        # Axes after stock are endpoint time and material profile at that endpoint.
        ends.append(
            [[frames[i, 0][0] for i in (0, 1)], [frames[0, j][-1] for j in (0, 1)]]
        )
        if sample and stock == 0:
            examples = np.stack(
                [frames[i, j] for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))]
            )
        audit.append(
            dict(
                count=n, core=smallest, tries=attempt + 1, r0=a.tolist(), r1=b.tolist()
            )
        )
    return (
        dict(frames=np.array(ends), box=box, ring=ring, hopper=hopper, empty=empty),
        audit,
        examples,
    )


def run(root, base, cell, count):
    folder = root / f"cell-{cell}"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    reject = Counter()
    for step in range(8 * count):
        seed = base + cell * 10000 + step
        offset = (0, -1, 1, 0)[(len(rows) + cell) % 4]
        try:
            data, stocks, sample = build(seed, cell, offset, cell == 0 and not rows)
        except Reject as e:
            reject[str(e)] += 1
            continue
        np.savez_compressed(folder / f"{seed}.npz", **data)
        if sample is not None:
            np.savez_compressed(root / "sample.npz", movies=sample)
        rows.append(dict(seed=seed, offset=offset, stocks=stocks))
        print(seed, len(rows), flush=True)
        if len(rows) == count:
            break
    assert len(rows) == count
    (folder / "manifest.json").write_text(json.dumps(dict(rows=rows, rejected=reject)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    for k in ("base", "cell", "count"):
        p.add_argument(k, type=int)
    run(**vars(p.parse_args()))
