"""Apply the original corresponding-token and spatially pooled distances to visible number choices."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from jepaeval.vjepa import IMAGENET_MEAN, IMAGENET_STD
from jepatrain.reeval import load_run


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def distances(features):
    if features.ndim != 4 or features.shape[:2] != (2, 10):
        raise ValueError(
            "Expected two count problems with two queries and eight candidates each"
        )
    out = {}
    for name, f in (
        ("corresponding", features),
        ("pooled", features.mean(-2, keepdim=True)),
    ):
        gaps = (f[:, :2, None] - f[:, None, 2:]).abs().mean((-1, -2))
        out[name] = gaps.cpu().tolist()
    return out


@torch.inference_mode()
def score_scene(data, target):
    images = data["images"].copy()
    if images.shape != (2, 10, 4, 128, 128, 3) or images.dtype != np.uint8:
        raise ValueError("Unexpected image bank")
    fill = np.median(data["empty"][0][data["ring"]], axis=0).astype(np.uint8)
    images[:, :, :, data["hopper"]] = fill
    real = (
        torch.from_numpy(images.reshape(20, 4, 128, 128, 3))
        .permute(0, 4, 1, 2, 3)
        .cuda()
    )
    batch = torch.zeros((20, 3, 32, 128, 128), device=real.device, dtype=torch.float32)
    batch[:, :, -4:] = real.float() / 255
    mean = batch.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1, 1)
    std = batch.new_tensor(IMAGENET_STD).view(1, 3, 1, 1, 1)
    tok = torch.as_tensor(
        7 * target.grid**2 + np.flatnonzero(data["box"]), device=real.device
    )
    embedded = target((batch - mean) / std, tok.expand(20, -1)).float()
    embedded = F.layer_norm(embedded, (embedded.shape[-1],))
    return distances(embedded.reshape(2, 10, *embedded.shape[1:]))


def run(data, refs, out):
    m = json.loads((data / "manifest.json").read_text())
    stamp = sha(data / "manifest.json")
    rows = m["rows"]
    expected = int(m["family"])
    if (
        expected != 94
        or len(rows) != len({r["seed"] for r in rows})
        or len(rows) != 256
        or not m["pilot_qualified"]
    ):
        raise ValueError("Invalid visible-only confirmation release")
    for j, parent in enumerate(("plain0", "plain1")):
        source = refs / parent
        if any(sha(source / file) != v for file, v in m["parents"][parent].items()):
            raise ValueError("Wrong source encoder")
        enc, target, pred, step = load_run(
            str(source), "weights_100000.pt", device="cuda"
        )
        if step != 100000:
            raise ValueError("Wrong source checkpoint")
        del enc, pred
        target.eval()
        for off in range(0, len(rows), 16):
            block = []
            for row in rows[off : off + 16]:
                f = data / row["file"]
                if row["seed"] // 1_000_000 != expected or sha(f) != row["sha256"]:
                    raise ValueError("Unexpected visible input")
                with np.load(f) as z:
                    block.append(dict(seed=row["seed"], scores=score_scene(z, target)))
            final = out / f"{parent}-{off:03d}.json"
            tmp = final.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    dict(parent=parent, stamp=stamp, rows=block), allow_nan=False
                )
            )
            tmp.replace(final)
            print("scenes_done", j * len(rows) + off + len(block), flush=True)
        del target
    (out / "complete.json").write_text(
        json.dumps(dict(stamp=stamp, parents=m["parents"]))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "refs", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.data, a.refs, a.out)
