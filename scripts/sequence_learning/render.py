"""Prepare the sealed 90M two-trip confirmation using the registered physics and ending banks."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from ending_calibration_items import Ineligible
from jepagen.limiter import RenderLimiter
from jepagen.sampler import Template, load_yaml
from two_trip_development import render_layout
from two_trip_endings import make_bank
from reversal_items import box_tokens


def build(root, cell, first, quota, training):
    folder = root / "scenes" / f"cell-{cell}"
    folder.mkdir(parents=True, exist_ok=True)
    limit = RenderLimiter(str(root / ".limiter"), 60)
    template = load_yaml("configs/v4b_small.yaml", Template)
    side, start = ("left", "right")[cell % 2], 1 + cell // 2
    template = template.model_copy(
        update={"scene": template.scene.model_copy(update={"hopper_sides": (side,)})}
    )
    rejected = Counter()
    rows = []
    for offset in range(10 * quota):
        seed = first + cell * 10_000 + offset

        def observe(worlds, settled, q):
            if training:
                return dict(box=box_tokens(worlds[0].ep))
            return make_bank(seed, worlds, settled, q, limit)

        try:
            data, record = render_layout(
                seed, start, template, limit, ending_observer=observe
            )
        except Ineligible as exc:
            rejected[str(exc)] += 1
            continue
        path = folder / f"{seed}.npz"
        np.savez_compressed(path, **data)
        rows.append(
            dict(
                **record,
                cell=cell,
                hopper_side=side,
                file=str(path.relative_to(root)),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
        if len(rows) == quota:
            break
    if len(rows) != quota:
        raise ValueError(f"Insufficient qualifying layouts in cell {cell}: {rejected}")
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=rows, exclusions=rejected), indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int, choices=range(4))
    p.add_argument("first", type=int)
    p.add_argument("quota", type=int)
    p.add_argument("--training", action="store_true")
    a = p.parse_args()
    build(a.root, a.cell, a.first, a.quota, a.training)
