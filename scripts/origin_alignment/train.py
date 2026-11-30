"""Fit the shared-origin intervention under two matched video pairing schedules."""

import argparse
from pathlib import Path

import numpy as np
import torch

from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from origin_alignment.trials import schedule
from set_comparison.train import embed
from shared_origin.train import cache, fit_head


@torch.inference_mode()
def fit_choices(head, x, valid, origins):
    em = embed(head, (x, valid))
    similarity = em[:, :, 0] @ em[:, :, 1].transpose(1, 2)
    margin = similarity.diagonal(dim1=1, dim2=2)[:, :, None] - similarity
    score = (margin > 0).float() + 0.5 * (margin == 0)
    same_origin = origins[:, :, None] == origins[:, None, :]
    stocks = torch.arange(16, device=x.device)
    # The input audit verifies the two adjacent physical quantities in this metadata order.
    same_quantity = (stocks[:, None] // 8 == stocks[None] // 8).expand_as(same_origin)
    different_branch = stocks[:, None] != stocks[None]
    return [
        float(score[subset].mean())
        for subset in (
            same_origin & different_branch,
            ~same_origin & same_quantity,
            ~same_quantity,
        )
    ]


def train_heads(x, valid, origins, seed, out, steps=10000):
    cells, aligned, decoupled, siblings = schedule(steps, 128643 + seed, len(x))
    assert np.array_equal(
        np.sort(aligned.reshape(-1, 4), 1), np.sort(decoupled.reshape(-1, 4), 1)
    )
    layout = torch.as_tensor(cells.repeat(2, axis=1), device=x.device)
    expected = torch.as_tensor(siblings.repeat(2, axis=1), device=x.device)
    choices = {}
    for j, (condition, sampled) in enumerate(
        (("aligned", aligned), ("decoupled", decoupled))
    ):
        stocks = torch.as_tensor(sampled.reshape(steps, 32, 2), device=x.device)
        same = origins[layout, stocks[..., 0]] == origins[layout, stocks[..., 1]]
        assert torch.equal(same, expected)
        for k, (target, compatible) in enumerate(
            (("branch", torch.zeros_like(same)), ("shared", same))
        ):
            arm = f"{condition}-{target}"
            h = fit_head(
                seed,
                x,
                valid,
                layout,
                stocks,
                compatible,
                (4 * seed + 2 * j + k) * steps,
                "alignment_step",
            )
            torch.save(h.state_dict(), out / f"plain{seed}-{arm}.pt")
            choices[arm] = fit_choices(h, x, valid, origins)
    return choices


def run(data, out, device):
    lock = read(Path(__file__).with_name("lock.json"))
    assert all(sha(data / n) == expected for n, expected in lock.items())
    rows = read(data / "rows.json")
    assert len(set(rows)) == len(rows) == 256
    out.mkdir(parents=True, exist_ok=True)
    for seed in (0, 1):
        enc = patch_encoder(data, seed, lock, device)
        det = Detector().to(device).eval()
        det.load_state_dict(
            torch.load(
                data / f"plain{seed}-wide.pt", map_location=device, weights_only=True
            )["detector"]
        )
        x, valid, origins = cache(data, rows, enc, det, ordered_origins=True)
        choices = train_heads(x, valid, origins, seed, out)
        np.savez_compressed(
            out / f"fit-{seed}.npz", ids=[Path(n).stem for n in rows], **choices
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("data", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
