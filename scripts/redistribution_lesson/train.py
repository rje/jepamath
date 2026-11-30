"""Hold each update's images and stock pairs fixed while switching the material correspondence."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from rearrangement.features import symmetric_loss
from resize_lesson.fit import schedule
from set_comparison.train import Comparator, objects


@torch.inference_mode()
def features(data, rows, enc, det):
    seq = []
    for n in rows:
        with np.load(data / n) as z:
            assert z["frames"].shape == (8, 2, 2, 128, 128, 3)
            seq.extend(objects(z["frames"].reshape(-1, 128, 128, 3), z, enc, det))
    cnt = torch.tensor([len(v) for v in seq], device=seq[0].device)
    x = pad_sequence(seq, batch_first=True)
    valid = torch.arange(x.shape[1], device=x.device) < cnt[:, None]
    return x.reshape(-1, 8, 2, 2, *x.shape[-2:]), valid.reshape(
        -1, 8, 2, 2, valid.shape[-1]
    )


def trial(head, x, mask, lay, stocks, flip, swaps):
    both = head(x[lay[:, None], stocks], mask[lay[:, None], stocks])
    # Each of the two profiles supplies a full two-start / two-end matching trial.
    start = both[:, :, 0].transpose(1, 2)
    end = both[:, :, 1].transpose(1, 2)
    if flip:
        end = end.flip(1)
    y = torch.cat([start, end], dim=2).reshape(-1, 4, start.shape[-1])
    return symmetric_loss(y, swaps)


def run(data, out, device, steps=10000):
    lock = read(Path(__file__).with_name("lock.json"))
    assert all(sha(data / k) == h for k, h in lock.items())
    rows = read(data / "rows.json")
    assert len(set(rows)) == len(rows) == 256
    out.mkdir(exist_ok=True, parents=True)
    for seed in (0, 1):
        enc = patch_encoder(data, seed, lock, device)
        det = Detector().to(device).eval()
        det.load_state_dict(
            torch.load(
                data / f"plain{seed}-wide.pt", map_location=device, weights_only=True
            )["detector"]
        )
        x, mask = features(data, rows, enc, det)
        layouts, stocks = schedule(steps, 128643 + seed, device)
        swaps = torch.zeros(32, dtype=torch.bool, device=device)
        np.savez_compressed(
            out / f"fit-{seed}.npz",
            counts=mask.sum(-1).cpu().numpy(),
            ids=[Path(v).stem for v in rows],
        )
        for flip, name in enumerate(("steady", "switched")):
            torch.manual_seed(218939 + seed)
            h = Comparator("sum").to(device)
            opt = torch.optim.AdamW(h.parameters(), lr=0.00005, weight_decay=0.01)
            for step, (lay, stock) in enumerate(
                zip(layouts[:, :16], stocks[:, :16], strict=True), 1
            ):
                loss = trial(h, x, mask, lay, stock, flip, swaps)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if step % 1000 == 0:
                    print(
                        "profile_step",
                        (seed * 2 + flip) * steps + step,
                        float(loss.detach()),
                        flush=True,
                    )
            torch.save(h.state_dict(), out / f"plain{seed}-{name}.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
