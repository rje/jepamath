"""Test one fixed within-trajectory parameter midpoint for consolidation, with matched controls."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from inventory_static.model import read, sha
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe
from dense_motion.color_count import cache as color_cache
from dense_motion.evaluate import cache as stock_cache
from dense_motion.paint_score import color_data, run as score, held


def weights(root):
    home = root.parent
    assert not read(home / "paint-diversity/summary.json")["qualify"]
    dest = root / "results"
    dest.mkdir(parents=True, exist_ok=True)
    for s in (0, 1):
        a = torch.load(
            home / "thin-motion/results" / f"thin-{s}.pt",
            weights_only=True,
            map_location="cpu",
        )
        b = torch.load(
            home / "paint-diversity/results" / f"paint-{s}.pt",
            weights_only=True,
            map_location="cpu",
        )
        assert list(a) == list(b)
        state = {k: (a[k] + b[k]) * 0.5 for k in a}
        assert all(t.is_floating_point() for t in state.values())
        torch.save(state, dest / f"paint-{s}.pt")
        p = dest / f"replay-{s}.pt"
        if not p.exists():
            p.symlink_to((home / "paint-diversity/results" / p.name).resolve())


def decide(root):
    # score() is the earlier registered comparison. The extra preservation test governs release here.
    score(root, False, release=False)
    result = read(root / "summary.json")
    rd = draws(4, 32, 370009)
    effects = {}
    for s in (0, 1):
        for shape in ("box", "cylinder"):
            frozen = color_data(root.parent / "paint-diversity", s, shape, "dev")[
                "paint_complete"
            ]
            blend = color_data(root, s, shape, "dev")["paint_complete"]
            effects[f"{s}_{shape}"] = {
                paint: describe(
                    (blend[:, i, 1:].astype(float) - frozen[:, i, 1:]).mean(1), rd
                )
                for paint, i in (("object", 1), ("both", 3))
            }
    result["midpoint_preservation"] = effects
    result["prior_gate"] = result["qualify"]
    result["qualify"] = result["prior_gate"] and all(
        t[1] > -0.05 for d in effects.values() for t in d.values()
    )
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    if result["qualify"]:
        lock = {f.name: sha(f) for f in (root / "results").glob("*.pt")}
        assert len(lock) == 4
        for name in ("held-lock.json", "midpoint-release.json"):
            (root / name).write_text(json.dumps(lock, indent=2) + "\n")
    print("midpoint", result["qualify"], effects, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--weights", action="store_true")
    p.add_argument("--cell", type=int)
    p.add_argument("--independent", action="store_true")
    a = p.parse_args()
    if a.weights:
        weights(a.root)
    elif a.cell is None:
        if a.independent:
            score(a.root, True)
        else:
            decide(a.root)
    elif a.independent:
        assert read(a.root / "midpoint-release.json") == read(a.root / "held-lock.json")
        held(a.root, a.cell)
    else:
        stock_cache(a.root, a.cell, False, ("replay", "paint"))
        color_cache(a.root, a.cell, True, paint=True)
