"""Reconstruct the fixed component reader from model-resolution RGB and verify per-inventory physical matching."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import label


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return __import__("hashlib").file_digest(f, "sha256").hexdigest()


def audit(root, family):
    quota = {93: 4, 94: 64}[family]
    rows = []
    incorrect = []
    count = 0
    causes = Counter()
    rejections = Counter()
    for cell in range(4):
        m = read(root / f"cell-{cell}/manifest.json")
        if len(m["rows"]) != quota:
            raise ValueError("Incomplete cell")
        causes.update(m["layout_exclusions"])
        for row in m["rows"]:
            seed = row["seed"]
            obs = row["observations"]
            path = root / row["file"]
            if (
                (seed - family * 1_000_000) // 10_000 != cell
                or row["cell"] != cell
                or len(obs) != 20
                or sha(path) != row["sha256"]
            ):
                raise ValueError("Invalid row fingerprint or class")
            with np.load(path) as z:
                if set(z.files) != {"images", "empty", "ring", "box", "hopper"} or z[
                    "images"
                ].shape != (2, 10, 4, 128, 128, 3):
                    raise ValueError("Unexpected visible input")
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                bg = z["empty"][-1].astype("int16")
                images = z["images"]
                for pair, lower in enumerate((2, 3)):
                    record = obs[10 * pair : 10 * pair + 10]
                    assert [v["count"] for v in record] == [
                        lower,
                        lower + 1,
                        *[lower] * 4,
                        *[lower + 1] * 4,
                    ]
                    assert record[0]["family"] != record[2]["family"] and (
                        (record[0]["length_m"] < record[2]["length_m"]) == (cell < 2)
                    )
                    for k in (
                        "area_m2",
                        "perimeter_m",
                        "max_object_area",
                        *(("min_object_area",) if lower == 3 else ()),
                    ):
                        for group in (record[:2], record[2:]):
                            assert np.allclose(
                                [v[k] for v in group], group[0][k], rtol=1e-12, atol=0
                            )
                    for i, v in enumerate(record):
                        d = (
                            np.abs(images[pair, i, -1].astype("int16") - bg).max(-1)
                            > 10
                        ) & keep
                        ids, n = label(d, np.ones((3, 3), bool))
                        inferred = int(
                            np.count_nonzero(
                                np.bincount(ids.ravel(), minlength=n + 1)[1:] >= 3
                            )
                        )
                        if inferred != v["rgb_components"]:
                            raise ValueError("Stored reader disagrees with raw RGB")
                        count += 1
                        if inferred != v["count"]:
                            incorrect.append(
                                dict(
                                    seed=seed,
                                    lower=lower,
                                    view=i,
                                    count=v["count"],
                                    components=inferred,
                                )
                            )
            rejections.update(row["rendering_rejections"])
            rows.append(row)
    if len({v["seed"] for v in rows}) != 4 * quota:
        raise ValueError("Layout overlap")
    return rows, dict(
        family=family,
        layouts=len(rows),
        displays=count,
        correct=count - len(incorrect),
        qualified=not incorrect,
        errors=incorrect,
        layout_rejections=dict(causes),
        drawing_rejections=dict(rejections),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("family", type=int, choices=(93, 94))
    a = p.parse_args()
    print(json.dumps(audit(a.root, a.family)[1], indent=2))
