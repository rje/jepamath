"""Lock the matched narrow and varied training stocks, independent of test images."""

import argparse
import json
import tarfile
from pathlib import Path

from geometry_lesson.stage import add, digest


def stage(root, weights):
    audit = json.loads((root / "fit/audit.json").read_text())
    out = root / "bundle"
    out.mkdir(exist_ok=True)
    lock = {}
    with tarfile.open(out / "scenes.tar", "w") as dst:

        def store(name, blob):
            add(dst, name, blob)
            return digest(blob)

        for arm, expected in (
            ("narrow", {"3": 1024, "4": 1024}),
            ("varied", {"2": 256, "3": 768, "4": 768, "5": 256}),
        ):
            a = audit[arm]
            assert (
                a["layouts"] == 256
                and a["stocks_by_quantity"] == expected
                and a["min_core"] >= 8
            )
            assert all(
                0.45 <= v <= 0.55
                for vals in a["shifted_correspondence"].values()
                for v in vals
            )
            rows = []
            for manifest in sorted((root / "fit").glob("cell-*/manifest.json")):
                for row in json.loads(manifest.read_text())["rows"]:
                    n = arm + "/" + str(row["seed"]) + ".npz"
                    rows.append([n, store(n, (manifest.parent / n).read_bytes())])
            assert len(set(r[0] for r in rows)) == len(rows) == 256
            name = arm + ".json"
            lock[name] = store(name, json.dumps(rows).encode())
        prior = json.loads(Path("scripts/set_comparison/lock.json").read_text())
        for seed in (0, 1):
            for kind in ("wide", "patch"):
                name = f"plain{seed}-{kind}.pt"
                lock[name] = store(name, (weights / name).read_bytes())
                assert lock[name] == prior[name]
    Path(__file__).with_name("lock.json").write_text(json.dumps(lock, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "weights"):
        p.add_argument(key, type=Path)
    stage(**vars(p.parse_args()))
