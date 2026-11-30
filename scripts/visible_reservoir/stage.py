"""Seal main- and side-tray endpoints without simulator labels in the fitting bundle."""

import argparse, io, json, tarfile
from pathlib import Path
import numpy as np
from geometry_lesson.stage import add, digest
from inventory_static.model import read


def stage(root, weights):
    fit = root / "fit"
    audit = read(fit / "audit.json")
    assert (
        audit["qualification"] and audit["layouts"] == 2048 and audit["min_path"] >= 8
    )
    for c in audit["cell_cues"]:
        assert all(0.475 <= v <= 0.525 for v in c)
    lock = {}
    names = []
    bundle = root / "bundle"
    bundle.mkdir(exist_ok=True)
    with tarfile.open(bundle / "scenes.tar", "w") as tar:

        def store(n, b):
            add(tar, n, b)
            lock[n] = digest(b)

        old = read(Path("scripts/quantity_lesson/lock.json"))
        for s in (0, 1):
            for part in ("patch", "wide"):
                n = f"plain{s}-{part}.pt"
                store(n, (weights / n).read_bytes())
                assert lock[n] == old[n]
        for m in sorted(fit.glob("cell-*/manifest.json")):
            for row in read(m)["rows"]:
                n = f"{row['seed']}.npz"
                with np.load(m.parent / n) as z:
                    b = io.BytesIO()
                    np.savez_compressed(
                        b,
                        **{
                            k: z[k]
                            for k in ("frames", "box", "ring", "hopper", "empty")
                        },
                    )
                    store(n, b.getvalue())
                names.append(n)
        assert len(set(names)) == len(names) == 2048
        store("rows.json", json.dumps(names).encode())
    Path(__file__).with_name("lock.json").write_text(json.dumps(lock, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "weights"):
        p.add_argument(key, type=Path)
    stage(**vars(p.parse_args()))
