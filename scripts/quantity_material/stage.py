"""Independently check both material changes and package each query and its frozen banks."""

import argparse, io, json, tarfile
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from geometry_lesson.stage import add, digest
from inventory_static.model import read
from quantity_material.cues import describe


def stage(root, trained, weights, perimeter=False, lock_path=None):
    out = root / "bundle"
    out.mkdir(exist_ok=True)
    prior = read(Path("scripts/quantity_lesson/score-lock.json"))
    lock = {}
    rows = []
    pixels = []
    outlines = []
    panel = "qualified" if perimeter else "confirmation"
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
            folder = root / panel / f"cell-{cell}"
            book = read(folder / "manifest.json")["rows"]
            for fam in ("dominant", "dispersed"):
                sel = [r for r in book if r["family"] == fam]
                assert len(sel) == 16
                for rank, r in enumerate(sel):
                    source = Path(r["source"]) if perimeter else root
                    src = source / "test" / fam / f"cell-{cell}"
                    specs = {
                        item["seed"]: item
                        for item in read(src / "manifest.json")["rows"]
                    }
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
                            expected_px = trial["area_px" if perimeter else "pixels"]
                            assert (difference == expected_px).all() and difference[
                                0
                            ] >= 8
                            if perimeter:
                                raw = source / "source" / fam / f"cell-{cell}"
                                source_row = next(
                                    item
                                    for item in read(raw / "manifest.json")["rows"]
                                    if item["seed"] == sid
                                )
                                dims = source_row["displays"][idx][role][
                                    "half_extents_m"
                                ]
                                all_dims = [v[:2] for v in dims] + specs[sid]["pairs"][
                                    idx
                                ]["half_sizes"][: 2 - role]
                                orig = np.array(all_dims[trial["target"]])
                                assert np.array_equal(orig, trial["old_dims"])
                                added = np.array(trial["new_dims"])
                                grown = np.array(trial["grown_dims"])
                                assert np.isclose(
                                    grown.sum() - orig.sum(),
                                    added.sum(),
                                    rtol=1e-8,
                                    atol=1e-12,
                                )
                                cue = describe(m)
                                assert (
                                    np.array_equal(cue[1], cue[2])
                                    and cue[1, 1] - cue[0, 1] == trial["perimeter_px"]
                                )
                                outlines.append(int(cue[1, 1] - cue[0, 1]))
                                bank = describe(
                                    (
                                        abs(
                                            z["frames"][2].astype(np.int16) - z["empty"]
                                        ).max(-1)
                                        > 10
                                    )
                                    & keep
                                )
                                assert np.array_equal(bank[:, 0], bank[:, 1])
                            else:
                                orig = specs[sid]["pairs"][idx]["half_sizes"][0]
                                grown = np.array(trial["grown_dims"])
                                added = np.array(trial["added_dims"])
                                assert np.isclose(
                                    4 * 0.018 * added.prod(),
                                    trial["added_volume_m3"],
                                    rtol=1e-8,
                                    atol=1e-12,
                                )
                            assert np.isclose(
                                grown.prod() - np.prod(orig),
                                added.prod(),
                                rtol=1e-8,
                                atol=1e-12,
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
                perimeter_matched_triplets=len(outlines),
            ),
            indent=2,
        )
    )
    lock_path = lock_path or (
        Path(__file__).resolve().parent.parent
        / ("perimeter_edit" if perimeter else "quantity_material")
        / "lock.json"
    )
    lock_path.write_text(json.dumps(lock, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "trained", "weights"):
        p.add_argument(k, type=Path)
    p.add_argument("--perimeter", action="store_true")
    p.add_argument("--lock-path", type=Path)
    stage(**vars(p.parse_args()))
