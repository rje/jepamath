"""Audit a fresh material-matched test panel without selecting scenes from model scores."""

import argparse, json, tarfile
from pathlib import Path
import numpy as np
from geometry_lesson.stage import add, digest
from inventory_static.model import read
from quantity_extension.render import signature


def run(root, lesson="redistribution_lesson"):
    out = root / "test-bundle"
    out.mkdir(exist_ok=True)
    lock = {}
    ids = set()
    pairs = 0
    with tarfile.open(out / "test.tar", "w") as tar:

        def store(n, b):
            add(tar, n, b)
            lock[n] = digest(b)

        for fam in ("dominant", "dispersed"):
            aud = read(root / "source" / fam / "audit.json")
            assert aud["layouts"] == 128 and all(
                aud[k]
                for k in (
                    "physically_matched_volume",
                    "exact_rgb_area_and_perimeter",
                    "exact_rgb_extreme_areas",
                    "maximum_component_aspect_matched",
                )
            )
            for c in range(4):
                src = root / "source" / fam / f"cell-{c}"
                folder = root / "test" / fam / f"cell-{c}"
                rows = read(folder / "manifest.json")["rows"]
                assert len(rows) == 32 and [v["seed"] for v in rows] == [
                    v["seed"] for v in read(src / "manifest.json")["rows"]
                ]
                rel = f"{fam}/cell-{c}/"
                store(
                    rel + "manifest.json",
                    json.dumps({"rows": [{"seed": v["seed"]} for v in rows]}).encode(),
                )
                for v in rows:
                    seed = v["seed"]
                    assert seed not in ids
                    ids.add(seed)
                    n = f"{seed}.npz"
                    with np.load(folder / n) as z, np.load(src / n) as orig:
                        f = z["frames"]
                        assert np.array_equal(f[0], orig["frames"]) and f.shape[:3] == (
                            3,
                            5,
                            2,
                        )
                        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                        for offset, layer in enumerate(f):
                            for pair in (
                                np.abs(layer.astype(np.int16) - z["empty"]).max(-1) > 10
                            ) & keep:
                                a, b = map(signature, pair)
                                assert (a[0], b[0]) == (3 + offset, 4 + offset) and a[
                                    1:
                                ] == b[1:]
                                pairs += 1
                    store(rel + n, (folder / n).read_bytes())
    meta = read(root / "source/cross-cues.json")["metrics"]["second_largest_area"]
    assert min(meta["opposed_layouts"]) >= 64 and pairs == 3840
    (root / "test-audit.json").write_text(
        json.dumps(
            dict(
                layouts=len(ids),
                matched_pairs=pairs,
                images=2 * pairs,
                opposed_layouts=meta["opposed_layouts"],
            ),
            indent=2,
        )
    )
    (Path(__file__).resolve().parent.parent / lesson / "test-lock.json").write_text(
        json.dumps(lock, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument(
        "--lesson",
        choices=("redistribution_lesson", "shared_origin"),
        default="redistribution_lesson",
    )
    run(**vars(p.parse_args()))
