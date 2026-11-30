"""Lock frozen heads and the two disjoint material panels used for independent confirmation."""

import argparse, json, tarfile
from pathlib import Path
import numpy as np
from geometry_lesson.stage import add, digest
from inventory_static.model import read
from quantity_extension.render import signature


def stage(root, six, older=None, shared=None, alignment_fit=None, reservoir_fit=None):
    out = root / "bundle"
    out.mkdir(exist_ok=True)
    lock = {}
    checks = {}
    seeds = set()
    fit = reservoir_fit if reservoir_fit is not None else alignment_fit
    if fit is not None:
        seeds.update(
            row["seed"]
            for m in sorted(fit.glob("cell-*/manifest.json"))
            for row in read(m)["rows"]
        )
        assert len(seeds) == (2048 if reservoir_fit is not None else 256)
    with tarfile.open(out / "scenes.tar", "w") as dst:

        def store(n, b):
            add(dst, n, b)
            lock[n] = digest(b)

        if fit is None:
            earlier = read(Path("scripts/quantity_lesson/score-lock.json"))
            current = read(shared / "results/weights.json")
            for seed in (0, 1):
                for arm in ("varied", "branch", "shared"):
                    n = f"plain{seed}-{arm}.pt"
                    folder = older if arm == "varied" else shared
                    store(n, (folder / "results" / n).read_bytes())
                    assert lock[n] == (earlier if arm == "varied" else current)[n]
        for name, src, offsets in (("primary", root, (0, 1, 2)), ("six", six, (2, 3))):
            pairs = 0
            for fam in ("dominant", "dispersed"):
                v = read(src / "source" / fam / "audit.json")
                assert v["layouts"] == 128 and all(
                    v[k]
                    for k in (
                        "physically_matched_volume",
                        "exact_rgb_area_and_perimeter",
                        "exact_rgb_extreme_areas",
                        "maximum_component_aspect_matched",
                    )
                )
                for c in range(4):
                    folder = src / "test" / fam / f"cell-{c}"
                    orig = src / "source" / fam / f"cell-{c}"
                    ids = [r["seed"] for r in read(folder / "manifest.json")["rows"]]
                    assert len(ids) == 32 and ids == [
                        r["seed"] for r in read(orig / "manifest.json")["rows"]
                    ]
                    rel = f"{name}/{fam}/cell-{c}/"
                    store(
                        rel + "manifest.json",
                        json.dumps({"rows": [{"seed": i} for i in ids]}).encode(),
                    )
                    for sid in ids:
                        assert sid not in seeds
                        seeds.add(sid)
                        n = f"{sid}.npz"
                        with np.load(folder / n) as z, np.load(orig / n) as o:
                            frames = z["frames"]
                            assert np.array_equal(frames[0], o["frames"])
                            keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                            for a in offsets:
                                masks = (
                                    abs(frames[a].astype(np.int16) - z["empty"]).max(-1)
                                    > 10
                                ) & keep
                                for m in masks:
                                    lo, hi = map(signature, m)
                                    assert (lo[0], hi[0]) == (3 + a, 4 + a) and lo[
                                        1:
                                    ] == hi[1:]
                                    pairs += 1
                        store(rel + n, (folder / n).read_bytes())
            assert pairs == 256 * 5 * len(offsets)
            opposed = read(src / "source/cross-cues.json")["metrics"][
                "second_largest_area"
            ]["opposed_layouts"]
            assert min(opposed) >= 64
            checks[name] = dict(
                layouts=256,
                matched_pairs=pairs,
                images=2 * pairs,
                opposed_layouts=opposed,
            )
    (root / "audit.json").write_text(json.dumps(checks, indent=2))
    dest = Path(__file__).with_name("lock.json")
    if fit is not None:
        lesson = (
            "visible_reservoir" if reservoir_fit is not None else "origin_alignment"
        )
        dest = Path("scripts") / lesson / "test-lock.json"
    dest.write_text(json.dumps(lock, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "six"):
        p.add_argument(k, type=Path)
    for k in ("older", "shared"):
        p.add_argument(k, type=Path, nargs="?")
    training = p.add_mutually_exclusive_group()
    training.add_argument("--alignment-fit", type=Path)
    training.add_argument("--reservoir-fit", type=Path)
    stage(**vars(p.parse_args()))
