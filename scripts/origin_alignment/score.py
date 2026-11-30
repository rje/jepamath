"""Score all four origin-alignment heads on the same fresh four/five and six panels."""

import argparse
import json
from pathlib import Path
import torch
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from metric_geometry.score import score_heads
from set_comparison.train import Comparator


def run(data, test, out, device):
    fit_lock = read(Path(__file__).with_name("lock.json"))
    lock = read(Path(__file__).with_name("test-lock.json"))
    assert all(sha(test / name) == digest for name, digest in lock.items())
    hashes = {}
    for seed in (0, 1):
        enc = patch_encoder(data, seed, fit_lock, device)
        det = Detector().to(device).eval()
        n = f"plain{seed}-wide.pt"
        assert sha(data / n) == fit_lock[n]
        det.load_state_dict(
            torch.load(data / n, map_location=device, weights_only=True)["detector"]
        )
        heads = {}
        for schedule in ("aligned", "decoupled"):
            for target in ("branch", "shared"):
                arm = f"{schedule}-{target}"
                model = Comparator("sum").to(device).eval()
                path = out / f"plain{seed}-{arm}.pt"
                hashes[path.name] = sha(path)
                model.load_state_dict(
                    torch.load(path, map_location=device, weights_only=True)
                )
                heads[arm] = model
        score_heads(test, out, enc, det, heads, seed, device)
    (out / "weights.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("data", "test", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
