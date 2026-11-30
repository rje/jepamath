"""Check independent visible footprints, motion labels and paired stationary pieces."""

import argparse, json
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from combined_detection.coverage import measure
from motion_grouping.render import motion_target


def audit(root, total):
    ids = set()
    counts = np.zeros(6, int)
    quality = []
    positions = []
    rejected = 0
    for c in range(4):
        dirs = [root / arm / f"cell-{c}" for arm in ("wide", "narrow")]
        manifests = [json.loads((d / "manifest.json").read_text()) for d in dirs]
        assert manifests[0] == manifests[1] and len(manifests[0]["rows"]) == total // 4
        rejected += sum(manifests[0]["rejected"].values())
        for record in manifests[0]["rows"]:
            seed = record["seed"]
            n = record["objects"]
            assert seed not in ids
            ids.add(seed)
            counts[n] += 1
            paths = np.asarray(record["paths"])
            assert (
                paths.shape == (n, 9, 2)
                and (paths[:, 0] == 0).all()
                and (abs(paths[:, 4]) > 0).any(1).all()
            )
            pairs = []
            for idx, folder in enumerate(dirs):
                with np.load(folder / f"{seed}.npz") as z:
                    clips = z["clips"]
                    m = z["reference"]
                    keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                    motion = np.stack([motion_target(clip) for clip in clips])
                    iou = (m & motion).sum((1, 2)) / (m | motion).sum((1, 2))
                    initial = clips[0, 0]
                    assert (
                        clips.shape == (n, 9, 128, 128, 3)
                        and (clips[:, 0] == initial).all()
                    )
                    assert np.array_equal(
                        abs(initial.astype(np.int16) - z["empty"]).max(-1) > 10,
                        m.any(0),
                    )
                    assert (
                        not (motion & ~keep).any()
                        and not (motion.sum(0) > 1).any()
                        and iou.min() >= 0.95
                    )
                    assert (
                        label(m.any(0), np.ones((3, 3)))[1] == n
                        and measure(m)[-1] == record["gaps"][idx]
                    )
                    core = min(x["min_core"] for x in record["checks"][idx]["measures"])
                    assert core >= 8
                    quality.append((iou.min(), core))
                    pairs.append((initial, m))
            wide, near = pairs
            delta = abs(wide[0].astype(np.int16) - near[0]).max(-1) > 10
            assert (
                np.array_equal(wide[1][1:], near[1][1:])
                and not (delta & ~(wide[1][0] | near[1][0])).any()
            )
            assert record["gaps"][0] >= 5 and record["gaps"][1] <= 3
            positions.append(record["gaps"])
    assert len(ids) == total and (counts[2:] == total // 4).all()
    out = dict(
        layouts=total,
        clips_per_arm=int(counts @ np.arange(6)),
        counts=counts[2:].tolist(),
        median_gaps=np.median(positions, 0).tolist(),
        min_motion_iou=float(np.min(quality, 0)[0]),
        min_core=int(np.min(quality, 0)[1]),
        rejected=rejected,
    )
    (root / "audit.json").write_text(json.dumps(out, indent=2))
    print(out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("total", type=int)
    audit(**vars(p.parse_args()))
