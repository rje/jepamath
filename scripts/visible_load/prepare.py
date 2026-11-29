"""Freeze historical readout coefficients and extract a small library of original claw sprites."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

r = Path("/mnt/data/jepamath/visible-load")
dst = Path(__file__).parent
root = r.parent / "payload-representation"
read = lambda p: json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


cert = read(root / "features/features.json")["files"]
orig = read(root / "results/margins.json")["models"]
weights = {}
audit = {}
for name in ("plain0", "plain1"):
    values = []
    for family in ("79", "98"):
        p = root / "features" / f"{name}-{family}.npz"
        assert sha(p) == cert[p.name]
        values.append(np.load(p)["features"])
    x = values[0].reshape(-1, 7680).astype(float)
    mean = x.mean(0)
    x -= mean
    scale = np.sqrt((x * x).sum(1).mean())
    x /= scale
    y = np.tile([1.0, -1.0, 1.0, -1.0], 256)
    k = x @ x.T
    k.flat[:: len(k) + 1] += 0.01 * np.diag(k).mean()
    coef = (x.T @ solve(k, y, assume_a="pos")) / scale
    intercept = -mean @ coef
    scores = values[1].astype(float) @ coef + intercept
    old = np.array(orig[name]["incoming_only"])
    assert np.allclose(scores, old, rtol=1e-8, atol=1e-9)
    weights[name] = coef
    weights[name + "_bias"] = intercept
    hit = scores * np.array([1, -1, 1, -1]) > 0
    audit[name] = dict(
        max_abs_error=float(abs(scores - old).max()), accuracy=hit.mean(0).tolist()
    )
np.savez_compressed(dst / "archived-probe.npz", **weights)
# Use pairs from retired 82M frames as hardware/ordinary payload exemplars, never as test layouts.
sprites = []
sources = []
for p in sorted((r.parent / "history-82m/cell-0").glob("*.npz")):
    with np.load(p) as z:
        a, b = z["queries"][:, 0, 16]
        diff = (a != b).any(2) & ~z["hopper"]
        yy, xx = np.where(diff)
        if not len(xx):
            continue
        x = int(np.rint(xx.mean()))
        y = int(yy.min()) - 1
        if x < 20 or x > 106 or y < 12 or y > 48:
            continue
        pair = np.stack([b, a])[:, y - 10 : y + 13, x - 10 : x + 11].copy()
        back = b[y - 10 : y + 13, x - 13 : x - 12]
        if not np.array_equal(back, b[y - 10 : y + 13, x + 15 : x + 16]):
            continue
        mask = np.any(np.abs(pair.astype(int) - back.astype(int)) > 10, axis=-1)
        if mask[0, :, 0].any() or mask[1, :, -1].any() or mask[:, -1].any():
            continue
        if mask[0].sum() < 10 or not 16 <= np.sum(mask[1] & ~mask[0]) <= 120:
            continue
        s = np.concatenate([pair, mask[:, :, :, None].astype("uint8") * 255], axis=-1)
        sprites.append(s)
        sources.append(p.stem)
        if len(sprites) == 24:
            break
assert len(sprites) == 24, len(sprites)
np.savez_compressed(dst / "hardware.npz", rgba=sprites)
(r / "archived-replay.json").write_text(
    json.dumps(dict(probes=audit, sprite_sources=sources), indent=2) + "\n"
)
print(audit, len(sprites))
