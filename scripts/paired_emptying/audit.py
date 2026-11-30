"""Read terminal occupancy of synchronized departures and test simple initial-picture cues."""

import argparse, json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.ndimage import binary_erosion, label
from inventory_static.model import read


def paired_relation(a, b):
    # The camera records both trays after each synchronized departure.
    # Pad both streams identically once empty. Duration cannot distinguish the pair.
    observations = np.column_stack(
        [np.pad(v, (0, 6 - len(v)), mode="edge") for v in (a, b)]
    )
    stopped = np.flatnonzero(~observations.all(1))
    assert len(stopped)
    t = int(stopped[0])
    if not observations[t].any():
        return 0
    if t + 1 < len(observations) and not observations[t + 1].any():
        return 1 if observations[t, 1] else -1
    return 2 if observations[t, 1] else -2


def measurements(root):
    ids = []
    meta = []
    occ = []
    features = defaultdict(list)
    for c, m in enumerate(sorted(root.glob("cell-*/manifest.json"))):
        for row in read(m)["rows"]:
            ids.append(row["seed"])
            meta.append((c, row["initial"]))
            with np.load(m.parent / f"{row['seed']}.npz") as z:
                ends = z["frames"][z["endpoints"]]
                masks = abs(ends.astype(np.int16) - z["empty"]).max(-1) > 10
                visible = masks.sum((1, 2)) >= 8
                assert visible[0] and not visible[-1] and visible[:-1].all()
                occ.append(visible)
                fg = masks[0]
                y, x = np.where(fg)
                cc, n = label(fg, np.ones((3, 3)))
                sizes = np.bincount(cc.ravel())[1:]
                sizes = sizes[sizes >= 3]
                colors = ends[0][fg].mean(axis=0)
                features["color"].append(colors)
                features["area"].append([fg.sum()])
                features["material"].append([row["material"]])
                features["center"].append([x.mean(), y.mean()])
                features["perimeter"].append([(fg & ~binary_erosion(fg)).sum()])
                features["largest_piece_area"].append([sizes.max()])
                # Compare raw RGB after subtracting each camera's observed empty tray.
                features["pixels"].append(
                    (ends[0].astype(np.float32) - z["empty"]).reshape(-1)
                )
    q = np.array(meta)[:, 1]
    cell = np.array(meta)[:, 0]
    n = len(q)
    assert len(set(ids)) == n and np.array_equal(
        np.unique(np.c_[cell, q], axis=0, return_counts=True)[1], np.full(16, n // 16)
    )
    relation = np.asarray([[paired_relation(a, b) for b in occ] for a in occ])
    assert np.array_equal(relation, np.clip(q[None, :] - q[:, None], -2, 2))
    equiv = relation == 0
    dist = {}
    for k, v in features.items():
        a = np.asarray(v, dtype=np.float64)
        # Work in small blocks for raw pixels when the independent panel is larger.
        if k == "pixels":
            sq = (a * a).sum(1)
            dist[k] = np.maximum(0, sq[:, None] + sq[None] - 2 * (a @ a.T))
        else:
            dist[k] = abs(a[:, None] - a[None]).sum(-1)
    return np.asarray(ids), cell, relation, dist


def audit(root):
    ids, cell, relation, dist = measurements(root)
    n = len(ids)
    equiv = relation == 0
    by = {k: [] for k in dist}
    groups = 0
    for i in range(n):
        per = {k: [] for k in dist}
        for c in range(4):
            for direction in (-1, 1):
                same = np.flatnonzero(equiv[i] & (cell == c) & (np.arange(n) != i))
                different = np.flatnonzero((relation[i] == direction) & (cell == c))
                if not len(same) or not len(different):
                    continue
                groups += 1
                for k, d in dist.items():
                    margin = d[i, different][None] - d[i, same][:, None]
                    per[k].append(float(((margin > 0) + 0.5 * (margin == 0)).mean()))
        for k in by:
            by[k].append(np.mean(per[k]))
    summary = dict(
        layouts=n,
        ordered_distinct_pairs=n * (n - 1),
        cue_agrees_with_audit=True,
        groups=groups,
        shortcut_accuracy={k: float(np.mean(a)) for k, a in by.items()},
    )
    (root / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    audit(**vars(p.parse_args()))
