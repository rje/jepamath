"""Audit held-out stock alternatives and lock exactly the inputs used for scoring."""

import argparse
import json
import tarfile
from pathlib import Path

import numpy as np

from geometry_lesson.stage import add, digest
from inventory_static.model import read
from quantity_extension.render import signature


def stage(root, six, weights):
    out = root / "eval-bundle"
    out.mkdir(exist_ok=True)
    lock = {}
    audit = {}
    seen = {
        r["seed"]
        for m in (root / "fit").glob("cell-*/manifest.json")
        for r in read(m)["rows"]
    }
    assert len(seen) == 256
    with tarfile.open(out / "scenes.tar", "w") as dst:

        def store(name, blob):
            add(dst, name, blob)
            lock[name] = digest(blob)

        training = read(Path(__file__).with_name("lock.json"))
        for seed in (0, 1):
            for k in ("patch", "wide", "narrow", "varied"):
                name = f"plain{seed}-{k}.pt"
                folder = weights if k in ("patch", "wide") else root / "results"
                store(name, (folder / name).read_bytes())
                if folder == weights:
                    assert lock[name] == training[name]
        for key, src, offsets in (("primary", root, (0, 1, 2)), ("six", six, (2, 3))):
            matched = 0
            retries = 0
            pixels = []
            ids = []
            for family in ("dominant", "dispersed"):
                source = src / "source" / family
                checks = read(source / "audit.json")
                assert checks["layouts"] == 128 and all(
                    checks[k]
                    for k in (
                        "physically_matched_volume",
                        "exact_rgb_area_and_perimeter",
                        "exact_rgb_extreme_areas",
                        "maximum_component_aspect_matched",
                    )
                )
                for cell in range(4):
                    idx = f"cell-{cell}"
                    folder = src / "test" / family / idx
                    rows = read(folder / "manifest.json")["rows"]
                    assert len(rows) == 32 and [r["seed"] for r in rows] == [
                        r["seed"] for r in read(source / idx / "manifest.json")["rows"]
                    ]
                    path = f"{key}/{family}/{idx}/"
                    store(
                        path + "manifest.json",
                        json.dumps(
                            {"rows": [{"seed": r["seed"]} for r in rows]}
                        ).encode(),
                    )
                    for rec in rows:
                        sid = rec["seed"]
                        assert sid not in seen
                        seen.add(sid)
                        ids.append(sid)
                        n = f"{sid}.npz"
                        with (
                            np.load(folder / n) as z,
                            np.load(source / idx / n) as orig,
                        ):
                            frames = z["frames"]
                            assert frames.shape == (
                                4,
                                5,
                                2,
                                128,
                                128,
                                3,
                            ) and np.array_equal(frames[0], orig["frames"])
                            keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                            for offset in offsets:
                                mask = (
                                    abs(
                                        frames[offset].astype(np.int16) - z["empty"]
                                    ).max(-1)
                                    > 10
                                ) & keep
                                for pair in mask:
                                    lo, hi = map(signature, pair)
                                    assert (lo[0], hi[0]) == (
                                        3 + offset,
                                        4 + offset,
                                    ) and lo[1:] == hi[1:]
                                    matched += 1
                        store(path + n, (folder / n).read_bytes())
                        for pair in rec["pairs"]:
                            retries += pair["placement_restarts"]
                            pixels.extend(pair["added_pixels"])
            assert len(ids) == 256
            cross = read(src / "source/cross-cues.json")["metrics"][
                "second_largest_area"
            ]
            assert min(cross["opposed_layouts"]) >= 64
            audit[key] = dict(
                layouts=len(ids),
                matched_pairs=matched,
                images=2 * matched,
                smallest_addition_pixels=min(pixels),
                placement_restarts=retries,
                opposed_layouts=cross["opposed_layouts"],
            )
    (root / "score-audit.json").write_text(json.dumps(audit, indent=2))
    Path(__file__).with_name("score-lock.json").write_text(
        json.dumps(lock, indent=2) + "\n"
    )
    print(audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "six", "weights"):
        p.add_argument(k, type=Path)
    stage(**vars(p.parse_args()))
