"""Combine independent streams into camera-stratified scores in the prespecified order."""

import argparse
from pathlib import Path
import numpy as np
from inventory_static.model import read
from pixel_detail.small_proposals import analyze


def run(root):
    for s in (0, 1):
        cells = []
        for stream in (306, 307):
            sub = root / str(stream)
            ids = [
                str(r["seed"])
                for f in sorted((sub / "scenes").glob("cell-*/manifest.json"))
                for r in read(f)
            ]
            with np.load(sub / f"seed-{s}.npz") as z:
                assert np.array_equal(ids, z["ids"]) and all(
                    stream * 1000000 <= int(k) < (stream + 1) * 1000000 for k in ids
                )
                cells.append({k: z[k].reshape(4, 32, *z[k].shape[1:]) for k in z.files})
        result = {}
        for k in cells[0]:
            a = np.concatenate([v[k] for v in cells], axis=1)
            result[k] = a.reshape(256, *a.shape[2:])
        assert len(set(result["ids"])) == 256
        np.savez_compressed(root / f"seed-{s}.npz", **result)
    analyze(root, None)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
