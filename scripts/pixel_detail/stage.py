"""Seal the two parent detectors and fresh paired six-piece pictures for the detail trial."""

import argparse, json, tarfile
from pathlib import Path
from inventory_static.model import read
from geometry_lesson.stage import add, digest
import numpy as np


def run(root, parents):
    lock = {}
    bundle = root / "bundle"
    bundle.mkdir(exist_ok=True)
    with tarfile.open(bundle / "scenes.tar", "w") as t:
        for s in (0, 1):
            f = parents / f"plain{s}-small.pt"
            b = f.read_bytes()
            lock[f.name] = digest(b)
            add(t, f.name, b)
        rows = []
        for cell in range(4):
            folder = root / "heldout-six" / f"cell-{cell}"
            metas = read(folder / "manifest.json")["rows"]
            assert len(metas) == 32 and sum(r["near"] for r in metas) == 16
            for r in metas:
                n = f"{r['seed']}.npz"
                f = folder / n
                with np.load(f) as z:
                    refs = z["objects"]
                    assert refs.shape == (2, 6, 128, 128) and np.array_equal(
                        refs[:, -1], z["ref"]
                    )
                    assert 11 <= refs[1, -1].sum() <= 19 and refs[0, -1].sum() >= 50
                    assert not (refs.sum(1) > 1).any()
                b = f.read_bytes()
                rows.append([n, digest(b)])
                add(t, "six/" + n, b)
        assert len(rows) == len({n for n, h in rows}) == 128
        b = json.dumps(rows).encode()
        add(t, "six/manifest.json", b)
        lock["six"] = digest(b)
    Path(__file__).with_name("lock.json").write_text(json.dumps(lock, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("parents", type=Path)
    run(**vars(p.parse_args()))
