"""Move identical inventories between physical containers and evaluate a wholly unmasked image."""

import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from appearance.frames import view
from dense_motion.evaluate import load, partition
from dense_motion.profile_transfer import matched
from instance_discovery.detect import frame_grid
from inventory_material.exact import (
    stock_scene,
    render_stocks,
    downsample,
    jepamath_engine,
)
from inventory_static.render import scene, positions, Reject
from inventory_static.model import read
from learned_contributions.evaluate import draws
from motion_affinity.terminal_confirm import FrozenModels
from motion_grouping.analyze import describe
from set_comparison.train import region_features


def capture(base, parts, regions, shape):
    sims = [stock_scene(base, 0.018, parts, shape, regions=regions)]
    for j in range(len(parts)):
        sims.append(
            stock_scene(
                base,
                0.018,
                parts[:j] + parts[j + 1 :],
                shape,
                regions=regions[:j] + regions[j + 1 :],
            )
        )
    for sim in sims:
        sim.step_to(0.75)
    # Split the renderer batch exactly as for prior matched controls.
    imgs = downsample(jepamath_engine.render_batch([s.eng for s in sims])[0], 128)
    im = imgs[0]
    m = abs(imgs[1:].astype(np.int16) - im).max(-1) > 10
    return im, m


def setup(sid, c, n, shape):
    base = scene(sid, c)
    tr = base.scene.box
    second = base.scene.hopper
    mid = (np.array(tr.center) + second.center) / 2
    cam = base.scene.camera.model_copy(
        update=dict(
            pos=(mid[0] + 0.015, mid[1] - 0.12, 0.86), lookat=(*mid, 0.03), fovy=56.0
        )
    )
    base = base.model_copy(
        update=dict(scene=base.scene.model_copy(update=dict(camera=cam)))
    )
    rng = np.random.default_rng([374119, sid])
    side = rng.uniform(0.013, 0.022, n)
    ratio = rng.uniform(0.8, 1.25, n) if shape == "box" else np.ones(n)
    dims = np.stack((side * np.sqrt(ratio), side / np.sqrt(ratio)), 1)
    inner = np.minimum(tr.inner_size, second.inner_size) / 2
    xy = positions(rng, np.linalg.norm(dims, axis=1), 0.10, inner)
    return base, list(zip(xy, dims, strict=True))


def make(sid, c, n, shape):
    base, parts = setup(sid, c, n, shape)
    empty = render_stocks(base, 0.018, [[]], shape)[0][0]
    imgs = []
    masks = []
    for names in (
        ["box"] * n,
        ["hopper"] * n,
        ["hopper" if j % 2 else "box" for j in range(n)],
    ):
        im, m = capture(base, parts, names, shape)
        if (
            (m.sum((1, 2)) < 12).any()
            or (m.sum(0) > 1).any()
            or m[:, [0, -1], :].any()
            or m[:, :, [0, -1]].any()
            or not np.array_equal(
                m.any(0), abs(im.astype(np.int16) - empty).max(-1) > 10
            )
        ):
            raise Reject("unresolved full-image removal")
        if not imgs:
            assert np.array_equal(im, render_stocks(base, 0.018, [parts], shape)[0][0])
        imgs.append(im)
        masks.append(m)
    return dict(frames=np.stack(imgs), truth=np.stack(masks), empty=empty)


def render(root, c, *, stream=374, ranks=4):
    folder = root / f"cell-{c}"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    reject = Counter()
    for rank in range(ranks):
        for n in range(2, 7):
            shape = ("box", "cylinder")[(rank + n + c) % 2]
            for attempt in range(500):
                sid = (
                    stream * 1_000_000
                    + c * 200000
                    + (5 * rank + n - 2) * 1000
                    + attempt
                )
                try:
                    z = make(sid, c, n, shape)
                except Reject as exc:
                    reject[str(exc)] += 1
                    continue
                np.savez_compressed(folder / f"{sid}.npz", **z)
                rows.append(dict(seed=sid, n=n, shape=shape))
                break
            else:
                raise RuntimeError((c, n, reject))
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejected=dict(reject))) + "\n"
    )


@torch.inference_mode()
def score(root, c, *, source=None, studies=None, prefix="out"):
    home = root.parent
    m = FrozenModels(home)
    units = read(home / "terminal-confirm/screen.json")["units"]
    folder = (source or root) / f"cell-{c}"
    if studies is None:
        studies = {"thin": home / "thin-motion", "paint": home / "paint-diversity"}
    nets = {
        (s, arm): load(study, s, arm) for s in (0, 1) for arm, study in studies.items()
    }
    full = np.ones((128, 128), bool)
    view_all = dict(box=np.ones((16, 16), bool), hopper=~full, ring=full)
    data = {}
    sizes = []
    for r in read(folder / "manifest.json")["rows"]:
        with np.load(folder / f"{r['seed']}.npz") as z:
            ims = np.concatenate([z["frames"], z["empty"][None]])
            ts = list(z["truth"]) + [np.empty((0, 128, 128), bool)]
            sizes.append([t.sum((1, 2)).mean() for t in ts[:3]])
            for s in (0, 1):
                grid = frame_grid(view(ims, "gray"), view_all, m.nets[s][0])
                for arm in (*studies, "verified"):
                    ms = (
                        ts
                        if arm == "verified"
                        else [
                            partition(v, full)[0]
                            for v in nets[s, arm](torch.from_numpy(ims)).numpy()
                        ]
                    )
                    vec = region_features(grid, ms)
                    x = pad_sequence(vec, batch_first=True)
                    valid = (
                        torch.arange(x.shape[1])
                        < torch.tensor([len(a) for a in vec])[:, None]
                    )
                    vals = m.heads[s](x, valid)[:, 0].double().numpy() / units[str(s)]
                    stats = []
                    for p, t, v in zip(ms, ts, vals, strict=True):
                        exact = len(p) == len(t)
                        stats.append(
                            [
                                exact and (not len(t) or matched(p, t).all()),
                                exact,
                                abs(v - len(t)) < 0.5,
                                len(p) - len(t),
                            ]
                        )
                    data.setdefault(f"{s}_{arm}", []).append(stats)
    np.savez_compressed(root / f"{prefix}-{c}.npz", area=sizes, **data)


def run(root):
    data = {}
    for c in range(4):
        with np.load(root / f"out-{c}.npz") as z:
            for k, v in z.items():
                data.setdefault(k, []).append(v)
    data = {k: np.concatenate(v) for k, v in data.items()}
    area = data.pop("area")
    rd = draws(4, 20, 374119)
    out = {}
    for k, v in data.items():
        out[k] = d = {}
        for j, cond in enumerate(("main", "companion", "split", "blank")):
            d[cond] = {
                stat: describe(v[:, j, i], rd)
                for i, stat in enumerate(
                    ("complete", "tally", "quantity", "count_bias")
                )
            }
            d[cond]["complete_change"] = describe(v[:, j, 0] - v[:, 0, 0], rd)
    result = dict(systems=out, mean_projected_area=area.mean(0).tolist())
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        {
            k: [round(d[j]["complete"][0], 3) for j in ("main", "companion", "split")]
            for k, d in out.items()
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.cell is None:
        run(a.root)
    else:
        render(a.root, a.cell)
        score(a.root, a.cell)
