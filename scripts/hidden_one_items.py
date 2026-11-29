"""Generate and audit paired, open and physically screened single-transfer movies."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from ending_calibration_items import Ineligible
from jepagen.limiter import RenderLimiter
from jepagen.sampler import load_yaml, Template
from jepagen.spec import ScreenMove, Episode
from mixed_count_design import digest
from site_choice_items import make


def screened(ep):
    up = ScreenMove(kind="screen_raise", t_start=0.80, t_end=0.99)
    down = ScreenMove(kind="screen_lower", t_start=6.60, t_end=6.75)
    return Episode.model_validate(
        ep.model_copy(update={"actions": [up, *ep.actions, down]}).model_dump()
    )


def pair(seed, start, t, lim):
    open_scene, gaps = make(seed, start, t, lim, realized=True, shadows=False)
    hopper = open_scene["hopper"]
    audit = dict(suffix_diff=[], airborne_visible=[], stock_leaks=0, placed_leaks=0)

    def observe(time, rgb, seg):
        k = int(round(time * 4))
        if 4 <= k <= 26:
            for j in range(3):
                audit["stock_leaks"] += int(((seg[j] > 0) & (seg[j] <= start)).sum())
                if j > 0 and k >= 21:
                    audit["placed_leaks"] += int((seg[j] == start + 1).sum())
        if k == 16:
            for j in (1, 2):
                labels = seg[j, :: seg.shape[1] // 128, :: seg.shape[2] // 128]
                audit["airborne_visible"].append(
                    int(((labels == start + 1) & ~hopper).sum())
                )
        if k in (24, 25, 26):
            audit["suffix_diff"].append(
                int(((rgb[1:] != rgb[:1]).any(-1) & ~hopper).sum())
            )

    hidden, hgaps = make(
        seed,
        start,
        t,
        lim,
        realized=True,
        shadows=False,
        query_transform=screened,
        observe=observe,
    )
    if audit["placed_leaks"] or audit["stock_leaks"] or max(audit["suffix_diff"]):
        raise Ineligible("visible endpoint or route-specific suffix")
    if min(audit["airborne_visible"]) < 3:
        raise Ineligible("invisible carried object")
    if not np.allclose(gaps, hgaps, atol=1e-6, rtol=0) or not np.array_equal(
        open_scene["alternatives"], hidden["alternatives"]
    ):
        raise Ineligible("screen changed endpoint physics or candidates")
    if not np.array_equal(open_scene["queries"][:, :4], hidden["queries"][:, :4]):
        raise Ineligible("screen changed the starting context")
    return {
        a + "_" + k: v
        for a, z in (("open", open_scene), ("hidden", hidden))
        for k, v in z.items()
    }, audit


def build(root, cell, first, count):
    start, side = 1 + cell // 2, ("left", "right")[cell % 2]
    t = load_yaml("configs/v4b_small.yaml", Template)
    t = t.model_copy(
        update={"scene": t.scene.model_copy(update={"hopper_sides": (side,)})}
    )
    folder = root / f"cell-{cell}"
    folder.mkdir(parents=True, exist_ok=True)
    lim = RenderLimiter(str(root / ".limiter"), 60)
    rows = []
    rejects = {}
    for seed in range(first + 10000 * cell, first + 10000 * cell + count * 10):
        try:
            z, audit = pair(seed, start, t, lim)
        except Ineligible as e:
            rejects[str(e)] = rejects.get(str(e), 0) + 1
            continue
        p = folder / f"{seed}.npz"
        np.savez_compressed(p, **z)
        rows.append(
            dict(
                seed=seed,
                start=start,
                hopper=side,
                file=str(p.relative_to(root)),
                sha256=digest(p),
                audit=audit,
            )
        )
        if len(rows) == count:
            break
    if len(rows) != count:
        raise ValueError(rejects)
    (folder / "manifest.json").write_text(json.dumps(dict(rows=rows, rejects=rejects)))
    print(cell, len(rows), rejects, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int, choices=range(4))
    p.add_argument("--first", type=int, default=52000000)
    p.add_argument("--count", type=int, default=64)
    a = p.parse_args()
    torch.set_num_threads(1)
    build(a.root, a.cell, a.first, a.count)
