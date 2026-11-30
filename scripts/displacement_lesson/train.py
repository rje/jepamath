"""Fit matched four-frame mover heads with the same RGB-derived targets and clip index draws."""

import argparse
from pathlib import Path
import numpy as np
import torch
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from mover_identity.train import fit, evaluate, load_training


def run(data, out, device):
    lock = read(Path(__file__).with_name("lock.json"))
    parts = []
    for key, count in (("standard", 768), ("mixed", 768), ("test", 128)):
        f = data / (key + ".json")
        assert sha(f) == lock[f.name]
        rows = read(f)
        assert len({Path(v[0]).stem for v in rows}) == len(rows) == count and all(
            sha(data / v[0]) == v[1] for v in rows
        )
        parts.append(rows)
    assert all(
        Path(a[0]).stem == Path(b[0]).stem for a, b in zip(*parts[:2], strict=True)
    )
    assert sum(a[0] != b[0] for a, b in zip(*parts[:2], strict=True)) == 256
    out.mkdir(exist_ok=True, parents=True)
    for s in (0, 1):
        enc = patch_encoder(data, s, lock, device)
        fg = Detector().to(device).eval()
        f = data / f"plain{s}-wide.pt"
        assert sha(f) == lock[f.name]
        fg.load_state_dict(
            torch.load(f, map_location=device, weights_only=True)["detector"]
        )
        for i, arm in enumerate(("standard", "mixed")):
            x, still, targets = load_training(data, parts[i], enc)
            del still
            if i == 0:
                y0 = targets
            else:
                assert torch.equal(y0, targets)
            assert len(x) == len(targets) == 2688
            offset = (2 * s + i) * 5000
            head = fit(x, targets, s, 4000, offset)
            del x, targets
            torch.save(head.state_dict(), out / f"plain{s}-{arm}.pt")
            vals = []
            for name, _, j in parts[2]:
                with np.load(data / name) as z:
                    d = {
                        k: z[k]
                        for k in ("frames", "reference", "ring", "box", "hopper")
                    }
                    full = evaluate(
                        d, j, enc, head, enc, fg, False, short_difference=True
                    )
                    d["frames"][:, 5:8] = z["slow"]
                    short = evaluate(
                        d, j, enc, head, enc, fg, False, short_difference=True
                    )
                    assert np.array_equal(full[:, 1:4], short[:, 1:4])
                    vals.append([full, short])
                if len(vals) % 32 == 0:
                    print("mover_step", offset + 4000 + len(vals), flush=True)
            np.savez_compressed(
                out / f"plain{s}-{arm}.npz",
                scores=vals,
                ids=[int(Path(v[0]).stem) for v in parts[2]],
            )
        del y0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
