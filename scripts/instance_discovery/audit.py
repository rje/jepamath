"""Check independent instance references for fresh spectra of inventory size."""

import argparse, json
from pathlib import Path
import numpy as np
from scipy.ndimage import label


def run(root):
    stats = {}
    for k in ("box", "cylinder"):
        sampled = []
        min_area = 10**6
        min_core = 10**6
        for f in sorted((root / k).glob("cell-*/manifest.json")):
            rows = json.loads(f.read_text())["rows"]
            assert len(rows) == 32
            for row in rows:
                min_core = min(min_core, row["min_core"])
                sampled.append(row["seed"])
                with np.load(f.parent / f"{row['seed']}.npz") as z:
                    keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                    all_masks = z["reference"]
                    assert z["frames"].shape == (
                        7,
                        128,
                        128,
                        3,
                    ) and all_masks.shape == (21, 128, 128)
                    for n, im in enumerate(z["frames"]):
                        a = n * (n - 1) // 2
                        b = n * (n + 1) // 2
                        refs = all_masks[a:b]
                        pixels = abs(im.astype(np.int16) - z["empty"]).max(-1) > 10
                        assert (
                            not (pixels & ~keep).any()
                            and np.array_equal(refs.any(0), pixels)
                            and not (refs.sum(0) > 1).any()
                        )
                        assert label(pixels, np.ones((3, 3)))[1] == n
                        for mask in refs:
                            assert label(mask, np.ones((3, 3)))[1] == 1
                            min_area = min(min_area, int(mask.sum()))
        assert len(set(sampled)) == 128 and min_core >= 8
        stats[k] = dict(
            layouts=128,
            quantities=list(range(7)),
            images=896,
            objects=2688,
            min_area=min_area,
            min_core=min_core,
            empty_images=128,
        )
    (root / "audit.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
