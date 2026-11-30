"""Independently check both material changes and package each query and its frozen banks."""

import argparse, io, json, tarfile
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from geometry_lesson.stage import add, digest
from inventory_static.model import read


def stage(root, trained, weights):
    out = root / "bundle"
    out.mkdir(exist_ok=True)
    prior = read(Path("scripts/quantity_lesson/score-lock.json"))
    lock = {}
    rows = []
    pixels = []
    seen = set()
    with tarfile.open(out / "scenes.tar", "w") as tar:

        def store(n, b):
            add(tar, n, b)
            lock[n] = digest(b)

        for s in (0, 1):
            for k in ("patch", "wide", "varied", "narrow"):
                n = f"plain{s}-{k}.pt"
                store(
                    n,
                    (
                        (weights if k in ("patch", "wide") else trained / "results") / n
                    ).read_bytes(),
                )
                assert lock[n] == prior[n]
        for cell in range(4):
            folder = root / "confirmation" / f"cell-{cell}"
            book = read(folder / "manifest.json")["rows"]
            for fam in ("dominant", "dispersed"):
                sel = [r for r in book if r["family"] == fam]
                assert len(sel) == 16
                src = root / "test" / fam / f"cell-{cell}"
                specs = {r["seed"]: r for r in read(src / "manifest.json")["rows"]}
                for rank, r in enumerate(sel):
                    sid = r["seed"]
                    assert sid not in seen
                    seen.add(sid)
                    file = f"{sid}.npz"
                    rows.append([cell, rank, fam, sid])
                    with np.load(src / file) as z, np.load(folder / file) as q:
                        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                        for role, trial in enumerate(r["trials"]):
                            idx = trial["index"]
                            assert role == trial["role"] and np.array_equal(
                                q["frames"][role, 0], z["frames"][2 - role, idx, role]
                            )
                            m = (
                                abs(
                                    q["frames"][role].astype(np.int16) - q["empty"]
                                ).max(-1)
                                > 10
                            ) & keep
                            assert [label(f, np.ones((3, 3)))[1] for f in m] == [
                                5,
                                5,
                                6,
                            ]
                            assert not (m[0] & ~m[1:]).any()
                            difference = m[1:].sum((1, 2)) - m[0].sum()
                            assert (difference == trial["pixels"]).all() and difference[
                                0
                            ] >= 8
                            orig = specs[sid]["pairs"][idx]["half_sizes"][0]
                            v1 = (
                                4
                                * 0.018
                                * (np.prod(trial["grown_dims"]) - np.prod(orig))
                            )
                            v2 = 4 * 0.018 * np.prod(trial["added_dims"])
                            assert np.isclose(
                                v1, v2, rtol=1e-8, atol=1e-12
                            ) and np.isclose(
                                v2, trial["added_volume_m3"], rtol=1e-8, atol=1e-12
                            )
                            pixels.append(int(difference[0]))
                        b = io.BytesIO()
                        np.savez_compressed(
                            b,
                            query=q["frames"],
                            bank=z["frames"][2],
                            **{k: z[k] for k in ("empty", "box", "ring", "hopper")},
                        )
                        store(file, b.getvalue())
        store("rows.json", json.dumps(rows).encode())
    assert len(rows) == 128 and len(pixels) == 256
    (root / "audit.json").write_text(
        json.dumps(
            dict(
                layouts=len(rows),
                triplets=len(pixels),
                min_pixels=min(pixels),
                median_pixels=float(np.median(pixels)),
                max_pixels=max(pixels),
            ),
            indent=2,
        )
    )
    Path(__file__).with_name("lock.json").write_text(json.dumps(lock, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "trained", "weights"):
        p.add_argument(k, type=Path)
    stage(**vars(p.parse_args()))
