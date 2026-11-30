"""Fit matched correspondence heads with only the training quantity range varied."""

import argparse
from pathlib import Path

import numpy as np
import torch

from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from rearrangement.features import symmetric_loss
from resize_lesson.fit import schedule
from set_comparison.train import Comparator, cache


def run(data, out, device):
    lock = read(Path(__file__).with_name("lock.json"))
    out.mkdir(parents=True, exist_ok=True)
    for seed in (0, 1):
        encoder = patch_encoder(data, seed, lock, device)
        det = Detector().to(device).eval()
        path = data / f"plain{seed}-wide.pt"
        assert sha(path) == lock[path.name]
        det.load_state_dict(
            torch.load(path, weights_only=True, map_location=device)["detector"]
        )
        layouts, stocks = schedule(10000, 128643 + seed, device)
        labels = torch.zeros(32, dtype=torch.bool, device=device)
        narrow_ids = None
        for index, arm in enumerate(("narrow", "varied")):
            path = data / f"{arm}.json"
            assert sha(path) == lock[path.name]
            rows = read(path)
            ids = [Path(n).stem for n, _ in rows]
            assert len(set(ids)) == len(rows) == 256 and all(
                sha(data / n) == digest for n, digest in rows
            )
            if narrow_ids is None:
                narrow_ids = ids
            else:
                assert narrow_ids == ids
            x, valid = cache(data, rows, "fit", encoder, det)
            torch.manual_seed(218939 + seed)
            head = Comparator("sum").to(device)
            opt = torch.optim.AdamW(head.parameters(), lr=0.00005, weight_decay=0.01)
            for step, (lay, stock) in enumerate(
                zip(layouts, stocks, strict=True), start=1
            ):
                both = head(x[lay[:, None], stock], valid[lay[:, None], stock])
                loss = symmetric_loss(
                    torch.cat((both[:, :, 0], both[:, :, 1]), 1), labels
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if step % 1000 == 0:
                    print(
                        "range_step",
                        (2 * seed + index) * 10000 + step,
                        float(loss.detach()),
                        flush=True,
                    )
            torch.save(head.state_dict(), out / f"plain{seed}-{arm}.pt")
            np.savez_compressed(
                out / f"plain{seed}-{arm}-fit.npz",
                ids=ids,
                counts=valid.sum(-1).cpu().numpy(),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("data", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
