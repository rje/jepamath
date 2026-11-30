"""Compare frozen group embeddings with and without their length on the same scene banks."""

import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from quantity_lesson.score import compare
from rearrangement.features import symmetric_loss
from resize_lesson.fit import schedule
from set_comparison.train import Comparator, cache, tally_margins
from set_trace.trace import panel


def squared_margin(q, b):
    dist = (
        (q[:, :, :, None, None, :] - b[:, None, None, :, :, :])
        .square()
        .sum(-1)
        .mean(-2)
    )
    return dist[..., 1] - dist[..., 0]


def shuffled(data, enc, det, seed, device):
    fit_lock = read(Path("scripts/quantity_lesson/lock.json"))
    name = "varied.json"
    assert sha(data / name) == fit_lock[name]
    rows = read(data / name)
    assert len(rows) == 256 and all(sha(data / n) == h for n, h in rows)
    x, v = cache(data, rows, "fit", enc, det)
    torch.manual_seed(218939 + seed)
    h = Comparator("sum").to(device)
    opt = torch.optim.AdamW(h.parameters(), lr=0.00005, weight_decay=0.01)
    layouts, stocks = schedule(10000, 128643 + seed, device)
    flips = torch.as_tensor(
        np.random.default_rng(219513 + seed).integers(2, size=(10000, 32)),
        device=device,
        dtype=torch.bool,
    )
    for step, (lay, stock, flip) in enumerate(
        zip(layouts, stocks, flips, strict=True), 1
    ):
        em = h(x[lay[:, None], stock], v[lay[:, None], stock])
        loss = symmetric_loss(torch.cat((em[:, :, 0], em[:, :, 1]), 1), flip)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 1000 == 0:
            print("metric_step", seed * 12000 + step, flush=True)
    return h.eval()


@torch.inference_mode()
def vectors(head, bank):
    x, v = bank
    return torch.cat(
        [
            head.set_net((head.object_net(q) * mask[..., None]).sum(-2))
            for q, mask in zip(x.split(8), v.split(8), strict=True)
        ]
    ).double()


def run(data, test, out, device):
    lock = read(Path(__file__).with_name("lock.json"))
    assert all(sha(test / n) == h for n, h in lock.items())
    prior = read(Path("scripts/quantity_lesson/lock.json"))
    out.mkdir(exist_ok=True, parents=True)
    for seed in (0, 1):
        enc = patch_encoder(data, seed, prior, device)
        n = f"plain{seed}-wide.pt"
        assert sha(data / n) == prior[n]
        det = Detector().to(device).eval()
        det.load_state_dict(
            torch.load(data / n, weights_only=True, map_location=device)["detector"]
        )
        hs = {"shuffled": shuffled(data, enc, det, seed, device)}
        torch.save(hs["shuffled"].state_dict(), out / f"plain{seed}-shuffled.pt")
        for arm in ("initial", "varied", "branch", "shared"):
            torch.manual_seed(218939 + seed)
            head = Comparator("sum").to(device).eval()
            if arm != "initial":
                head.load_state_dict(
                    torch.load(
                        test / f"plain{seed}-{arm}.pt",
                        weights_only=True,
                        map_location=device,
                    )
                )
            hs[arm] = head
        for index, (name, offsets) in enumerate(
            (("primary", (0, 1, 2)), ("six", (2, 3)))
        ):
            banks = [
                panel(test / name / fam, enc, det, offsets)
                for fam in ("dominant", "dispersed")
            ]
            vals = dict(left_ids=banks[0][3], right_ids=banks[1][3])
            for kind, regions in enumerate(("detected", "reference")):
                counts = [
                    torch.as_tensor(x[2][..., kind], device=device) for x in banks
                ]
                for pair, m in compare(*counts, offsets, tally_margins).items():
                    vals[("tally" if kind == 0 else "oracle") + "_" + pair] = m
                for arm, h in hs.items():
                    embs = [vectors(h, bank[kind]) for bank in banks]
                    for rule in ("raw", "normalized"):
                        x, y = [
                            F.normalize(v, dim=-1) if rule == "normalized" else v
                            for v in embs
                        ]
                        for pair, m in compare(x, y, offsets, squared_margin).items():
                            vals[f"{arm}_{rule}_{regions}_{pair}"] = m
            np.savez_compressed(out / f"{name}-{seed}.npz", **vals)
            print("metric_step", seed * 12000 + 11000 + index, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "test", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
