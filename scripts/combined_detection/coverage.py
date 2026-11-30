"""Compare motion-footprint training support with independently scored material layouts."""

import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from geometry_lesson.pixel_baseline import reference

METRICS = ("smallest_area", "area_ratio", "longest_aspect", "closest_gap")


def measure(masks):
    coords = [np.argwhere(m) for m in masks]
    areas = [len(c) for c in coords]
    sides = [np.ptp(c, axis=0) + 1 for c in coords]
    trees = [cKDTree(c) for c in coords]
    distance = min(
        tree.query(c)[0].min() for i, tree in enumerate(trees) for c in coords[i + 1 :]
    )
    return [
        min(areas),
        max(areas) / min(areas),
        max(s.max() / s.min() for s in sides),
        distance,
    ]


def extract(root):
    rows = []
    with tarfile.open(root / "bundle/scenes.tar") as tar:
        for entry in tar:
            arm, _, file = entry.name.partition("/")
            if arm not in ("base", "broader") or not file.endswith(".npz"):
                continue
            with np.load(io.BytesIO(tar.extractfile(entry).read())) as z:
                clips = z["clips"][:, [0, 4, 8]].astype(np.int16)
                m = (abs(clips[:, 0] - clips[:, 1]).max(-1) > 10) & (
                    abs(clips[:, 0] - clips[:, 2]).max(-1) > 10
                )
                rows.append([arm, int(Path(file).stem), 0, len(m), *measure(m)])
    assert len(rows) == 512
    for arm in ("dominant", "dispersed"):
        for manifest in sorted((root / arm).glob("cell-*/manifest.json")):
            for row in json.loads(manifest.read_text())["rows"]:
                seed = row["seed"]
                with np.load(manifest.parent / f"{seed}.npz") as z:
                    keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                    for j, im in enumerate(z["frames"].reshape(-1, 128, 128, 3)):
                        m = reference(z, arm, j, im, keep)
                        rows.append([arm, seed, j, len(m), *measure(m)])
    assert len(rows) == 3072
    (root / "coverage-inputs.json").write_text(json.dumps(rows))


def analyze(root):
    rows = json.loads((root / "coverage-inputs.json").read_text())
    report = {
        "units": ["pixels", "ratio", "ratio", "pixel-center distance"],
        "measures": METRICS,
    }
    material = {
        (arm, seed, j): x
        for arm, seed, j, _, *x in rows
        if arm in ("dominant", "dispersed")
    }
    for seed in (0, 1):
        seed_report = {}
        with np.load(root / "results" / f"plain{seed}.npz") as z:
            for n in (3, 4):
                train = np.array(
                    [
                        x
                        for arm, _, _, count, *x in rows
                        if arm in ("base", "broader") and count == n
                    ]
                )
                xs, outcomes = [], []
                for arm in ("dominant", "dispersed"):
                    for layout, evidence in zip(
                        z[arm + "_ids"], z[arm][:, 0], strict=True
                    ):
                        for j, record in enumerate(evidence):
                            if record[1, 0] == n:
                                xs.append(material[arm, layout, j])
                                q, p, _, m = record[1]
                                outcomes.append([p == q, p == q and m == q])
                x, y = np.asarray(xs), np.asarray(outcomes)
                assert len(x) == 1280 and len(train) == 128
                metrics = {}
                for i, key in enumerate(METRICS):
                    low = key in ("smallest_area", "closest_gap")
                    cut = float(np.quantile(train[:, i], 0.05 if low else 0.95))
                    hard = x[:, i] < cut if low else x[:, i] > cut

                    def rates(keep):
                        return (
                            dict(
                                n=int(keep.sum()),
                                exact=float(y[keep, 0].mean()),
                                every_mask=float(y[keep, 1].mean()),
                            )
                            if keep.any()
                            else dict(n=0)
                        )

                    metrics[key] = dict(
                        cut=cut,
                        training_median=float(np.median(train[:, i])),
                        test_median=float(np.median(x[:, i])),
                        tail=rates(hard),
                        remainder=rates(~hard),
                    )
                seed_report[str(n)] = metrics
        report[str(seed)] = seed_report
    (root / "coverage.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=["extract", "analyze"])
    args = parser.parse_args()
    (extract if args.action == "extract" else analyze)(args.root)
