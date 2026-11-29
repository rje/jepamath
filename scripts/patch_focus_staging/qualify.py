"""Independent, pretraining-free qualification of the new rendered panels."""

from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, time
import numpy as np
from position_direction_qualify import score_pixels, wins
import argparse

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("study", type=Path)
r = p.parse_args().study


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def exact(q, box, hp):
    ix = np.arange(21)
    ix[[18, 19]] = ix[[19, 18]]
    assert np.array_equal(q[0, :21], q[1, ix]) and not np.array_equal(
        q[0, 18], q[0, 19]
    )
    ext = np.argwhere(box.repeat(8, 0).repeat(8, 1))
    roi = (np.indices(hp.shape)[0] < ext[:, 0].min()) & ~hp
    sign = np.sign(ext[:, 1].mean() - np.argwhere(hp)[:, 1].mean())
    xs = []
    for query in q:
        a = []
        for k in (19, 20):
            mask = (np.abs(query[k].astype(float) - query[0]).max(-1) > 10) & roi
            a.append(np.nonzero(mask)[1].mean() if mask.any() else np.nan)
        xs.append(sign * (a[1] - a[0]))
    return [xs[1] - xs[0]]


def check(spec):
    name, base, n, prefix = spec
    src = r / name
    lights = ("lit", "unshadowed")
    stats = {l: [] for l in lights}
    rejected = Counter()
    ids = set()
    for c in range(4):
        p = src / f"{prefix}-{c}" / "manifest.json"
        while not p.is_file():
            time.sleep(3)
        m = json.loads(p.read_text())
        assert len(m["rows"]) == n // 4
        rejected.update(m.get("rejects", {}))
        for row in m["rows"]:
            seed = row["seed"]
            assert (
                base + 10000 * c <= seed < base + 10000 * c + 1000 and seed not in ids
            )
            assert (
                row["start"] == 1 + c // 2 and row["hopper"] == ("left", "right")[c % 2]
            )
            ids.add(seed)
            f = src / row["file"]
            assert sha(f) == row["sha256"]
            with np.load(f) as z:
                for l in lights:
                    if name.startswith("crossed"):
                        assert (
                            np.asarray(row[l]["toward_box_m"])[:4] * [-1, 1, -1, 1]
                            > 0.015
                        ).all()
                        x = score_pixels(z, l)
                        d = x[:, 1] - x[:, 0]
                        stats[l].append([d[1] - d[0], d[3] - d[2], d[1] - d[2]])
                    elif name.startswith("exact"):
                        assert (
                            np.asarray(row[l]["toward_box_m"]) * [-1, 1] > 0.015
                        ).all()
                        stats[l].append(
                            exact(z[l + "_queries"], z[l + "_box"], z[l + "_hopper"])
                        )
                    else:
                        q = z[l + "_queries"]
                        alts = z[l + "_alternatives"]
                        mask = z[l + "_hopper"]
                        assert q.shape == (3, 32, 128, 128, 3) and alts.shape == (
                            12,
                            4,
                            128,
                            128,
                            3,
                        )
                        assert np.array_equal(q[0, :12], q[1, :12]) and np.array_equal(
                            q[0, :12], q[2, :12]
                        )
                        assert (
                            np.max(
                                np.sum(
                                    (q[1, [15, 16]] != q[2, [15, 16]]).any(-1) & ~mask,
                                    axis=(1, 2),
                                )
                            )
                            >= 6
                        )
                        assert min(row["approach_gaps_m"]) > 0.02
    scores = {l: wins(np.array(v)).mean(0).tolist() for l, v in stats.items() if v}
    assert all(min(values) > 0.75 for values in scores.values()), scores
    return name, dict(layouts=n, rejects=dict(rejected), pixel_order=scores), ids


specs = [
    ("ordinary-confirm", 66000000, 256, "test"),
    ("exact-confirm", 67000000, 128, "cell"),
    ("crossed-confirm", 68000000, 128, "cell"),
]
seen = set()
results = {}
with ThreadPoolExecutor(3) as pool:
    for name, stats, ids in pool.map(check, specs):
        assert not seen.intersection(ids)
        seen.update(ids)
        results[name] = stats
        print(name, stats, flush=True)
(r / "qualification.json").write_text(json.dumps(results, allow_nan=False, indent=1))
