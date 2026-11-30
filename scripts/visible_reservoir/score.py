"""Test reservoir-trained heads on independent quantity matching and paired conservation edits."""

import argparse, json
from pathlib import Path
import torch
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from metric_geometry.score import score_heads
from quantity_material.score import run as score_edits
from set_comparison.train import Comparator


@torch.inference_mode()
def run(data, test, edits, out, device):
    folder = Path(__file__).resolve().parent
    fit_lock = read(folder / "lock.json")
    test_lock = read(folder / "test-lock.json")
    edit_lock = read(folder / "edit-lock.json")
    assert all(sha(test / n) == expected for n, expected in test_lock.items())
    assert all(sha(edits / n) == expected for n, expected in edit_lock.items())
    fit_ids = {int(Path(n).stem) for n in read(data / "rows.json")}
    edit_ids = {row[3] for row in read(edits / "rows.json")}
    test_ids = {int(Path(n).stem) for n in test_lock if n.endswith(".npz")}
    assert len(fit_ids | edit_ids | test_ids) == 2048 + 128 + 512
    hashes = {}
    for seed in (0, 1):
        enc = patch_encoder(data, seed, fit_lock, device)
        det = Detector().to(device).eval()
        n = f"plain{seed}-wide.pt"
        assert sha(data / n) == fit_lock[n]
        det.load_state_dict(
            torch.load(data / n, weights_only=True, map_location=device)["detector"]
        )
        heads = {}
        for arm in ("side", "sequence", "shuffled", "varied"):
            p = (edits if arm == "varied" else out) / f"plain{seed}-{arm}.pt"
            hashes[p.name] = sha(p)
            h = Comparator("sum").to(device).eval()
            h.load_state_dict(torch.load(p, weights_only=True, map_location=device))
            heads[arm] = h
        score_heads(test, out, enc, det, heads, seed, device)
    score_edits(edits, out / "edits", device, trace_length=True, reservoir_heads=out)
    (out / "weights.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "test", "edits", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
