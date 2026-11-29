"""Verify and bind the physically qualified movies for temporal learning."""

import argparse
from collections import Counter
import json
from pathlib import Path
import tarfile
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from scipy.ndimage import label
from paired_future_train import atomic_json
from parent_crosscheck import sha
from jepatrain.placement_eval import intervals

ROOT = Path("/mnt/data/jepamath/visible-rearrangements")


def inspect(root, r):
    p = root / r["file"]
    if sha(p) != r["sha256"]:
        raise ValueError("Changed movie")
    with np.load(p) as z:
        q = z["queries"].astype(np.int16)
        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
        accuracy = []
        for i, n in enumerate((3, 4)):
            v = r["physical"][i]
            if (
                v["count"] != n
                or v["median_travel_m"] < 0.065
                or v["min_core_pixels"] < 8
            ):
                raise ValueError("Incorrect physical correspondence")
            correct = []
            for frame in np.concatenate([q[i, :4], q[i, -4:]]):
                mask = (np.abs(frame - z["empty"]).max(-1) > 10) & keep
                cc, num = label(mask, np.ones((3, 3), bool))
                correct.append(
                    np.count_nonzero(
                        np.bincount(cc.ravel(), minlength=num + 1)[1:] >= 3
                    )
                    == n
                )
            accuracy.append(np.mean(correct))
        if (
            abs(
                r["physical"][0]["total_footprint_m2"]
                - r["physical"][1]["total_footprint_m2"]
            )
            > 1e-14
        ):
            raise ValueError("Material differs between competing movies")
    return accuracy


def run(root, split):
    first, n = {"train": (105000000, 256), "heldout": (106000000, 64)}[split]
    d = root / split
    scenes = d / "scenes"
    blocks = [
        json.loads((scenes / f"cell-{i}/manifest.json").read_text()) for i in range(4)
    ]
    rows = []
    for i, b in enumerate(blocks):
        ids = [r["seed"] for r in b["rows"]]
        if (
            len(ids) != n
            or sorted(set(ids)) != ids
            or not all(first + i * 10000 <= s < first + i * 10000 + n * 10 for s in ids)
        ):
            raise ValueError("Wrong seed block")
        rows.extend(b["rows"])
    with ProcessPoolExecutor(8) as pool:
        ok = np.array(list(pool.map(partial(inspect, scenes), rows, chunksize=4)))
    per_class = {str(i + 3): intervals(ok[:, i]) for i in (0, 1)}
    qualified = all(v[1] > 0.99 for v in per_class.values())
    report = dict(
        qualified=qualified,
        layouts=len(rows),
        endpoint_rgb=per_class,
        exclusions=dict(sum((Counter(b["exclusions"]) for b in blocks), Counter())),
    )
    atomic_json(d / "qualification.json", report)
    if not qualified:
        raise RuntimeError("Endpoint readability gate missed")
    out = d / "inputs"
    out.mkdir(exist_ok=True)
    archive = out / "movies.tar"
    with tarfile.open(archive.with_suffix(".part"), "w") as tar:
        for r in rows:
            tar.add(scenes / r["file"], arcname=r["file"])
    archive.with_suffix(".part").replace(archive)
    parents = json.loads(
        (root.parent / "payload-history/payload/manifest.json").read_text()
    )["parents"]
    m = dict(
        split=split,
        rows=[{k: r[k] for k in ("seed", "sha256", "file")} for r in rows],
        parents=parents,
        generator=(root / "generator-commit").read_text().strip(),
        protocol=sha(root / "frozen-protocol.md"),
        archive=sha(archive),
        qualification=sha(d / "qualification.json"),
    )
    atomic_json(out / "manifest.json", m)
    atomic_json(
        Path(__file__).with_name(f"{split}-identity.json"),
        dict(manifest=sha(out / "manifest.json")),
    )
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("train", "heldout"))
    run(ROOT, p.parse_args().split)
