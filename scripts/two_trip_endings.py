"""Attach independent jittered ending banks to the 16 previously qualified two-trip movies."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ending_calibration_items import render
from jepagen.limiter import RenderLimiter
from jepagen.sampler import Template, load_yaml
from reversal_items import box_tokens
from two_trip_development import render_layout


def make_bank(seed, worlds, settled, movies, limiter, *, allow_empty=False):
    template = worlds[0].ep
    box = box_tokens(template)
    max_objects = len(template.objects)
    rng = np.random.default_rng([seed, 841])
    # Each physical identity receives the same offset across all four outcomes.
    angles = rng.uniform(0, 2 * np.pi, (4, max_objects))
    radius = rng.uniform(0.006, 0.012, (4, max_objects))
    offsets = np.stack((np.cos(angles), np.sin(angles)), axis=-1) * radius[..., None]
    candidates = []
    counts = []
    for i, state in enumerate(settled):
        inside = [o for o in state if o["region"] == "box"]
        counts.append(len(inside))
        for v, offset in enumerate(offsets):
            objects = []
            for index, obj in enumerate(inside):
                oid = obj["id"]
                x, y, z = obj["pos"]
                objects.append(
                    template.objects[oid].model_copy(
                        update={
                            "id": index,
                            "start_region": "box",
                            "start_quat": tuple(obj["quat"]),
                            "start_pos": (
                                x + offset[oid, 0],
                                y + offset[oid, 1],
                                z + 0.001,
                            ),
                        }
                    )
                )
            candidates.append(
                template.model_copy(
                    update={
                        "actions": [],
                        "objects": objects,
                        "episode_id": f"two-trip-ending-{seed}-{i}-{v}",
                    }
                )
            )
    rgb, positions, events = render(
        candidates, np.array([0.75, 1.0, 1.25, 1.5]), limiter, box
    )
    if list(map(len, positions)) != np.repeat(counts, 4).tolist() or any(events):
        raise ValueError("Candidate simulation changed the requested inventory")
    mask = box.repeat(8, 0).repeat(8, 1)
    grouped = rgb.reshape(len(worlds), 4, 4, 128, 128, 3)
    for i in range(len(worlds)):
        if allow_empty and counts[i] == 0:
            continue
        changed = (grouped[i] != movies[i, -4:][None]).any(-1).any(1)
        if np.min((changed & mask).sum(axis=(1, 2))) < 6:
            raise ValueError(
                "An ending candidate is a near-copy of the observed reveal"
            )
    return dict(alternatives=rgb, box=box)


def attach(root, out):
    manifest = json.loads((root / "manifest.json").read_text())
    template = load_yaml("configs/v4b_small.yaml", Template)
    out.mkdir(parents=True, exist_ok=True)
    limiter = RenderLimiter(str(out / ".limiter"), 60)
    rows = []
    for row in manifest["rows"]:
        seed = row["seed"]
        prior = root / f"{seed}.npz"
        if hashlib.sha256(prior.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Original movie changed")
        spec = template.model_copy(
            update={
                "scene": template.scene.model_copy(
                    update={"hopper_sides": (row["side"],)}
                )
            }
        )

        def observe(worlds, settled, q):
            return make_bank(seed, worlds, settled, q, limiter)

        arrays, _ = render_layout(
            seed, row["starting_count"], spec, limiter, ending_observer=observe
        )
        with np.load(prior) as reference:
            if any(
                not np.array_equal(reference[k], arrays[k]) for k in reference.files
            ):
                raise ValueError("Re-rendered histories changed")
        output = out / f"{seed}.npz"
        np.savez_compressed(
            output, box=arrays["box"], alternatives=arrays["alternatives"]
        )
        rows.append(
            dict(
                seed=seed,
                query_sha256=row["sha256"],
                bank_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
            )
        )
    (out / "manifest.json").write_text(
        json.dumps(
            dict(rows=rows, layout_count=len(rows), banks_per_history=4), indent=2
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    attach(a.root, a.out)
