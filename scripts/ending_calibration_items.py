"""Fresh one-transfer endings and route-independent, spatially balanced candidate banks."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import jepamath_engine
import numpy as np
import torch
from scipy.spatial.distance import cdist

from c6_items import hopper_px
from hidden_count_followup import save
from jepagen.backends.rust_backend import RustBackend
from jepagen.limiter import RenderLimiter
from jepagen.sampler import Manifest, Template, load_yaml, sample_episode
from jepagen.spec import Episode, Transfer
from jepatrain.data import downsample
from mixed_count_design import digest
from reversal_items import box_tokens

COUNTS = (2, 3, 2, 3)
OFFSETS = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]]) * 0.066
SEEDS = {
    ("dev", "equal"): 17200000,
    ("dev", "matched"): 17300000,
    ("test", "equal"): 17400000,
    ("test", "matched"): 17500000,
}


class Ineligible(Exception):
    pass


def episode(base, name, stock, move=None):
    objects = []
    for i, (xy, radius, region) in enumerate(stock):
        tray = getattr(base.scene, region)
        half = 0.022
        objects.append(
            base.objects[0].model_copy(
                update={
                    "id": i,
                    "color": base.objects[0].color,
                    "shape": "cylinder",
                    "size": (radius, half),
                    "mass": 1200 * np.pi * radius**2 * half,
                    "start_region": region,
                    "start_pos": (*xy, tray.wall_thickness + half + 0.004),
                    "start_quat": (1.0, 0.0, 0.0, 0.0),
                }
            )
        )
    raw = base.model_copy(
        update={
            "episode_id": name,
            "objects": objects,
            "glides": [],
            "violation": None,
            "twin_of": None,
            "actions": [move] if move else [],
        }
    )
    return Episode.model_validate(raw.model_dump())


def render(episodes, times, limiter, box, observe=None):
    sims = [RustBackend(ep, limiter) for ep in episodes]
    frames, positions, events = [], [], []
    pix = box.repeat(8, 0).repeat(8, 1)
    for t in times:
        for sim in sims:
            sim.step_to(t)
        limiter.acquire()
        rgb, seg = jepamath_engine.render_batch([b.eng for b in sims])
        frames.append(downsample(rgb, 128))
        if observe is not None:
            observe(t, frames[-1], seg)
        if t >= times[-4]:
            for i, sim in enumerate(sims):
                inside = [o for o in sim.frame_state().objects if o["region"] == "box"]
                mask = seg[i, :: seg.shape[1] // 128, :: seg.shape[2] // 128]
                if any(np.count_nonzero((mask == o["id"] + 1) & pix) < 3 for o in inside):
                    raise Ineligible("a cylinder has fewer than three visible box pixels")
    for sim in sims:
        positions.append({o["id"]: o["pos"] for o in sim.frame_state().objects if o["region"] == "box"})
        events.append(sim.events)
    return np.stack(frames, axis=1), positions, events


def scene(seed, material, template, limiter):
    base = sample_episode(template, Manifest(), "train", seed)
    if not base.objects:
        raise Ineligible("no sampled color")
    rng = np.random.default_rng([seed, 467])
    bx = np.array(base.scene.box.center)
    hp = np.array(base.scene.hopper.center)
    t = rng.uniform(0.0135, 0.016)
    r = rng.uniform(0.033, 0.047)
    sizes = {2: [3 * t, 3 * t], 3: [t, t, 4 * t]} if material == "matched" else {2: [r] * 2, 3: [r] * 3}
    fixed = bx + rng.permutation(OFFSETS + rng.uniform(-0.005, 0.005, (4, 2)))
    banks, queries, missing, picks = [], [], [], []
    for n in (2, 3):
        for j in range(4):
            xy = fixed[(np.arange(n) + j) % 4]
            banks.append(episode(base, f"bank-{n}-{j}", [(p, s, "box") for p, s in zip(xy, sizes[n])]))
    for j, n in enumerate(COUNTS):
        xy = bx + rng.permutation(OFFSETS + rng.uniform(-0.009, 0.009, (4, 2)))
        missing.append(xy[2])
        stock = [(p, s, "box") for p, s in zip(xy, sizes[n])]
        if j < 2:
            pick = n - 1
            stock[pick] = (hp, sizes[n][pick], "hopper")
            src, dst, drop = "hopper", "box", xy[pick]
        else:
            pick = n
            stock.append((xy[n], r, "box"))
            src, dst, drop = "box", "hopper", hp
        picks.append(pick)
        move = Transfer(src=src, dst=dst, t_start=1.0, t_end=5.25, drop_xy=tuple(drop), pick_id=pick)
        queries.append(episode(base, f"query-{j}", stock, move))
    box = box_tokens(base)
    q, pos, events = render(queries, np.arange(32) / 4, limiter, box)
    for j, n in enumerate(COUNTS):
        if set(pos[j]) != set(range(n)):
            raise Ineligible("incorrect final inventory")
        if [e["object_id"] for e in events[j] if e["event"] in ("grasp", "release")] != [picks[j]] * 2:
            raise Ineligible("incorrect transfer")
    local = []
    for j, n in enumerate(COUNTS):
        xy = [np.array(pos[j][i][:2]) for i in range(n)]
        if n == 2:
            xy.append(missing[j])
        theta = rng.uniform(0, 2 * np.pi)
        shift = 0.006 * np.array([np.cos(theta), np.sin(theta)])
        for c in (2, 3):
            local.append(
                episode(base, f"local-{j}-{c}", [(p + shift, s, "box") for p, s in zip(xy, sizes[c])])
            )
    alt, pp, _ = render(banks + local, np.arange(4) / 4 + 0.5, limiter, box)
    for i, loc in enumerate(pp):
        n = (2 if i < 4 else 3) if i < 8 else 2 + i % 2
        if set(loc) != set(range(n)):
            raise Ineligible("incorrect candidate inventory")
    bp = [np.array(list(p.values()))[:, :2] for p in pp[:8]]
    pix = box.repeat(8, 0).repeat(8, 1)

    def changed(a, b):
        return int(((a != b).any(-1).any(0) & pix).sum())

    if any(
        changed(alt[i], alt[j]) < 6 for start in (0, 4) for i, j in combinations(range(start, start + 4), 2)
    ):
        raise Ineligible("duplicate candidate layouts")
    spatial, displacement = [], []
    for j, n in enumerate(COUNTS):
        qp = np.array(list(pos[j].values()))[:, :2]
        delta = abs(cdist(qp, np.concatenate(bp[:4])).mean() - cdist(qp, np.concatenate(bp[4:])).mean())
        if delta > 0.001:
            raise Ineligible("bank spatial means differ by over 1 mm")
        spatial.append(float(delta))
        legal = range(4) if n == 2 else range(4, 8)
        if min(changed(q[j, -4:], alt[i]) for i in [*legal, 8 + 2 * j + n - 2]) < 6:
            raise Ineligible("near-identical legal rendering")
        gaps = [cdist(qp, bp[i]) for i in legal]
        displacement.append(float(min(0.5 * (ds.min(0).mean() + ds.min(1).mean()) for ds in gaps)))
    mask, ring = hopper_px(base, 128, 8)
    meta = dict(
        seed=seed,
        radii=sizes,
        displacement=displacement,
        spatial_imbalance=spatial,
        query_xy=[list(p.values()) for p in pos],
        candidate_xy=[list(p.values()) for p in pp],
        events=events,
    )
    return dict(queries=q, alternatives=alt, box=box, hopper=mask, ring=ring), meta


def main(root, split, material):
    folder = root / f"{split}-{material}"
    folder.mkdir(parents=True, exist_ok=False)
    limit = RenderLimiter(str(root / ".limiter"), 60)
    template = load_yaml("configs/v4b_small.yaml", Template)
    count = {"dev": 12, "test": 64}[split]
    records = []
    rejects = {}
    for seed in range(SEEDS[split, material], SEEDS[split, material] + count * 30):
        try:
            arrays, rec = scene(seed, material, template, limit)
        except Ineligible as e:
            rejects[seed] = str(e)
            continue
        p = folder / f"{seed}.npz"
        np.savez_compressed(p, **arrays)
        rec["sha256"] = digest(p)
        records.append(rec)
        if len(records) == count:
            break
    save(folder / "manifest.json", dict(split=split, material=material, scenes=records, rejected=rejects))
    print(folder, len(records), Counter(rejects.values()), flush=True)
    if len(records) != count:
        raise RuntimeError("insufficient validated scenes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("material", choices=["equal", "matched"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    main(args.root, args.split, args.material)
