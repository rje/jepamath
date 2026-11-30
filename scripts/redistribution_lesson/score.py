"""Compare frozen correspondence heads on untouched four/five construction trials."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from quantity_lesson.score import compare
from set_comparison.train import Comparator, bank_margins, tally_margins, embed
from set_trace.trace import panel


@torch.inference_mode()
def run(data, test, trained, out, device, lesson="redistribution_lesson"):
    package = Path(__file__).resolve().parent.parent / lesson
    lock = read(package / "lock.json")
    assert all(sha(test / n) == h for n, h in read(package / "test-lock.json").items())
    out.mkdir(exist_ok=True, parents=True)
    hashes = {}
    for s in (0, 1):
        enc = patch_encoder(data, s, lock, device)
        det = Detector().to(device).eval()
        n = f"plain{s}-wide.pt"
        assert sha(data / n) == lock[n]
        det.load_state_dict(
            torch.load(data / n, weights_only=True, map_location=device)["detector"]
        )
        offsets = (0, 1, 2)
        l, r = [panel(test / k, enc, det, offsets) for k in ("dominant", "dispersed")]
        assert len(set(l[3] + r[3])) == 256
        results = dict(left_ids=l[3], right_ids=r[3])

        def record(name, x, y, metric):
            for pair, v in compare(x, y, offsets, metric).items():
                results[name + "_" + pair] = v

        for i, k in enumerate(("tally", "oracle")):
            record(
                k,
                *[torch.as_tensor(bank[2][..., i], device=device) for bank in (l, r)],
                tally_margins,
            )
        for arm in (
            ("branch", "shared")
            if lesson == "shared_origin"
            else ("steady", "switched")
        ):
            n = f"plain{s}-{arm}.pt"
            hashes[n] = sha(trained / n)
            head = Comparator("sum").to(device).eval()
            head.load_state_dict(
                torch.load(trained / n, map_location=device, weights_only=True)
            )
            for i, k in enumerate(("detected", "reference")):
                x, y = [embed(head, bank[i]) for bank in (l, r)]
                record(arm + "_" + k, x, y, bank_margins)
        np.savez_compressed(out / f"primary-{s}.npz", **results)
        print("scored seed", s, flush=True)
    (out / "weights.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "test", "trained", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--lesson",
        choices=("redistribution_lesson", "shared_origin"),
        default="redistribution_lesson",
    )
    run(**vars(p.parse_args()))
